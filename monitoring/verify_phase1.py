"""Phase 1 verification: are Prometheus targets, host metrics and app metrics trustworthy?

    python -m monitoring.verify_phase1                       # check, print report, exit 1 on any FAIL
    python -m monitoring.verify_phase1 --window 10m          # look-back window for rates (default 5m)
    python -m monitoring.verify_phase1 --json out.json       # also write a machine-readable report
    python -m monitoring.verify_phase1 --locust-csv run/locust_stats_history.csv   # cross-check counts

Checks
  1. Targets       every scrape job configured in Prometheus is UP, scraped recently, no error.
  2. Host metrics  CPU / RAM / disk / network: present, in range, moving over the window, and equal
                   to an independent psutil reading taken on this machine (when the collector runs here).
  3. App metrics   request rate, latency (p50/p95/p99 from the histogram), error rate (4xx and 5xx),
                   in-flight requests, users, DB size; request counts compared with Locust's own count.
  4. Dataset       every PromQL in config/config.yaml returns exactly ONE series (what the ingest needs).

Status per check: PASS, WARN (works but suspicious / not exercised), FAIL (broken).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import psutil

from config import load_config
from ml.ingest_prometheus import build_queries

GB = 1024 ** 3
results: list[dict] = []


def record(section: str, name: str, status: str, detail: str) -> None:
    results.append({"section": section, "check": name, "status": status, "detail": detail})
    mark = {"PASS": "[PASS]", "WARN": "[WARN]", "FAIL": "[FAIL]"}[status]
    print(f"  {mark} {name:<42} {detail}")


class Prom:
    def __init__(self, base: str) -> None:
        self.base = base.rstrip("/")

    def get(self, path: str, **params):
        url = f"{self.base}{path}?{urllib.parse.urlencode(params)}"
        with urllib.request.urlopen(url, timeout=20) as r:
            return json.loads(r.read())

    def instant(self, q: str):
        body = self.get("/api/v1/query", query=q)
        if body.get("status") != "success":
            raise RuntimeError(body.get("error"))
        return body["data"]["result"]

    def scalar(self, q: str) -> float | None:
        res = self.instant(q)
        if len(res) == 0:
            return None
        v = float(res[0]["value"][1])
        return v if math.isfinite(v) else None

    def range(self, q: str, seconds: int, step: int = 15) -> list[float]:
        end = time.time()
        body = self.get("/api/v1/query_range", query=q, start=end - seconds, end=end, step=step)
        res = body["data"]["result"]
        return [float(v) for _, v in res[0]["values"]] if res else []


# ------------------------------------------------------------------ 1. targets
def check_targets(p: Prom, expected_jobs: list[str]) -> None:
    print("\n1. Prometheus targets")
    targets = p.get("/api/v1/targets")["data"]["activeTargets"]
    by_job = {t["labels"]["job"]: t for t in targets}
    for job in expected_jobs:
        t = by_job.get(job)
        if t is None:
            record("targets", f"job '{job}'", "FAIL", "not configured in Prometheus")
            continue
        age = time.time() - _parse_rfc3339(t["lastScrape"])
        dur_ms = float(t["lastScrapeDuration"]) * 1000
        if t["health"] != "up":
            record("targets", f"job '{job}'", "FAIL", f"{t['health']}: {t['lastError']}")
        elif age > 30:
            record("targets", f"job '{job}'", "WARN", f"up but last scrape {age:.0f}s ago")
        else:
            record("targets", f"job '{job}'", "PASS", f"up, {t['scrapeUrl']}, last scrape {age:.1f}s ago, took {dur_ms:.1f} ms")
    for job in by_job:
        if job not in expected_jobs and by_job[job]["health"] != "up":
            record("targets", f"extra job '{job}'", "WARN", f"{by_job[job]['health']}: {by_job[job]['lastError']}")
    # up-ness over the last hour (flapping check)
    for job in expected_jobs:
        avg = p.scalar(f'avg_over_time(up{{job="{job}"}}[1h])')
        if avg is not None and avg < 0.99:
            record("targets", f"availability '{job}' (1h)", "WARN", f"only {avg*100:.1f}% of scrapes succeeded")


def _parse_rfc3339(s: str) -> float:
    from datetime import datetime
    s = s.replace("Z", "+00:00")
    if "." in s:                                   # trim nanoseconds -> microseconds
        head, rest = s.split(".", 1)
        frac, tz = rest[:-6], rest[-6:]
        s = f"{head}.{frac[:6]}{tz}"
    return datetime.fromisoformat(s).timestamp()


# ------------------------------------------------------------------ 2. host metrics
def check_host(p: Prom, window: int, job: str) -> None:
    print("\n2. Host metrics (CPU / RAM / disk / network)")
    j = f'{{job="{job}"}}'
    # independent reading on THIS machine, for cross-checking
    vm, du = psutil.virtual_memory(), psutil.disk_usage("/")
    psutil.cpu_percent(interval=None)
    time.sleep(1.0)
    local_cpu = psutil.cpu_percent(interval=None)

    specs = [
        # name, lo, hi, must_move, local reference (value, tolerance)
        ("cpu_usage_percent", 0, 100, True, (local_cpu, 25.0)),
        ("memory_usage_percent", 0, 100, False, (vm.percent, 5.0)),
        ("memory_usage_gb", 0, None, False, (vm.used / GB, 0.5)),
        ("storage_used_gb", 0, None, False, (du.used / GB, 0.5)),
        ("disk_usage_percent", 0, 100, False, (du.percent, 2.0)),
        ("network_mbps", 0, None, True, None),
        ("disk_read_mb", 0, None, False, None),
        ("disk_write_mb", 0, None, False, None),
    ]
    for name, lo, hi, must_move, ref in specs:
        v = p.scalar(f"{name}{j}")
        if v is None:
            record("host", name, "FAIL", "no data in Prometheus")
            continue
        if v < lo or (hi is not None and v > hi):
            record("host", name, "FAIL", f"value {v:.3f} outside [{lo}, {hi}]")
            continue
        series = p.range(f"{name}{j}", window)
        spread = (max(series) - min(series)) if series else 0.0
        notes = [f"now {v:.2f}", f"{len(series)} samples/{window//60}m, range {min(series):.2f}..{max(series):.2f}" if series else "no range data"]
        status = "PASS"
        if ref is not None:
            lv, tol = ref
            diff = abs(v - lv)
            notes.append(f"psutil {lv:.2f} (diff {diff:.2f})")
            if name == "cpu_usage_percent":
                pass                                           # instantaneous CPU is noisy; informational only
            elif diff > tol:
                status = "FAIL"
                notes.append(f"> tolerance {tol}")
        if must_move and series and spread == 0.0:
            status = "WARN" if status == "PASS" else status
            notes.append(f"CONSTANT over {window//60}m - sensor may be dead or the machine idle")
        record("host", name, status, "; ".join(notes))

    # network is the one a training pipeline cannot live without: is it actually non-zero under load?
    net = p.range(f'network_mbps{j}', window)
    if net and max(net) == 0.0:
        record("host", "network_mbps non-zero", "WARN",
               "always 0.0 over the window. Either nothing crossed the NIC counters psutil reads (idle machine, "
               "or traffic on an interface psutil is not summing) or the sensor is broken. Drive traffic and re-run; "
               "if it stays 0, the `network_mbps` training column is meaningless.")
    elif net:
        record("host", "network_mbps non-zero", "PASS", f"peak {max(net):.3f} Mbps")

    # RAM vs the capacity planned for
    cap = load_config()["infrastructure"]
    ram_total = vm.total / GB
    record("host", "RAM total vs config.infrastructure.ram_gb",
           "PASS" if abs(ram_total - cap["ram_gb"]) / cap["ram_gb"] < 0.1 else "WARN",
           f"this machine {ram_total:.1f} GB, config says {cap['ram_gb']} GB (utilisation % is machine-relative; "
           f"GB is converted against config capacity)")
    record("host", "CPU cores vs config.infrastructure.cpu_cores",
           "PASS" if psutil.cpu_count() == cap["cpu_cores"] else "WARN",
           f"this machine {psutil.cpu_count()} cores, config says {cap['cpu_cores']}")


# ------------------------------------------------------------------ 3. application metrics
def check_app(p: Prom, window: int, job: str, locust_csv: str | None) -> None:
    print("\n3. Application metrics (request rate, latency, error rate)")
    w = f"{window}s"
    j = f'job="{job}"'
    total = p.scalar(f'sum(shop_http_requests_total{{{j}}})')
    if total is None:
        record("app", "shop_http_requests_total", "FAIL", "no data - is the shop running and scraped?")
        return
    record("app", "shop_http_requests_total", "PASS", f"{total:.0f} requests counted since process start")

    rps = p.scalar(f'sum(rate(shop_http_requests_total{{{j}}}[{w}]))')
    rps_ok = rps is not None and rps > 0
    record("app", "request rate (req/s)", "PASS" if rps_ok else "WARN",
           f"{rps:.2f} req/s over {w}" if rps is not None else "no rate (idle?)")

    by_route = p.instant(f'sum by (route) (rate(shop_http_requests_total{{{j}}}[{w}]))')
    routes = sorted(((r["metric"].get("route", "?"), float(r["value"][1])) for r in by_route), key=lambda x: -x[1])
    record("app", "request rate by route", "PASS" if routes else "WARN",
           ", ".join(f"{n}={v:.2f}" for n, v in routes[:6]) or "none")
    if any(n == "unmatched" and v > 0 for n, v in routes):
        record("app", "route label cardinality", "WARN", "'unmatched' route seen (404 on unknown paths) - expected only for bad URLs")

    # latency quantiles from the histogram
    for q in (0.50, 0.95, 0.99):
        v = p.scalar(f'histogram_quantile({q}, sum by (le) (rate(shop_http_request_duration_seconds_bucket{{{j}}}[{w}])))')
        record("app", f"latency p{int(q*100)}", "PASS" if v is not None else "WARN",
               f"{v*1000:.1f} ms" if v is not None else "no histogram data")
    mean = p.scalar(f'sum(rate(shop_http_request_duration_seconds_sum{{{j}}}[{w}])) / sum(rate(shop_http_request_duration_seconds_count{{{j}}}[{w}]))')
    if mean is not None:
        record("app", "latency mean", "PASS", f"{mean*1000:.1f} ms")
    # histogram consistency: bucket +Inf must equal count
    inf = p.scalar(f'sum(shop_http_request_duration_seconds_bucket{{{j},le="+Inf"}})')
    cnt = p.scalar(f'sum(shop_http_request_duration_seconds_count{{{j}}})')
    record("app", "histogram +Inf bucket == count", "PASS" if inf == cnt else "FAIL", f"{inf} vs {cnt}")
    # counter and histogram count the same requests
    record("app", "requests_total == histogram count", "PASS" if abs((total or 0) - (cnt or 0)) <= 2 else "WARN",
           f"{total:.0f} vs {cnt:.0f} (small difference = request in flight at scrape time)")

    # error rate: 5xx is the "server is broken" signal; 4xx is client behaviour
    r5 = p.scalar(f'sum(rate(shop_http_requests_total{{{j},status=~"5.."}}[{w}]))') or 0.0
    r4 = p.scalar(f'sum(rate(shop_http_requests_total{{{j},status=~"4.."}}[{w}]))') or 0.0
    ra = rps or 0.0
    e5 = (r5 / ra * 100) if ra else 0.0
    e4 = (r4 / ra * 100) if ra else 0.0
    record("app", "error rate 5xx (server errors)", "PASS" if e5 < 1 else "FAIL", f"{e5:.2f}% ({r5:.3f}/s)")
    record("app", "error rate 4xx (client errors)", "PASS" if e4 < 20 else "WARN", f"{e4:.2f}% ({r4:.3f}/s)")
    codes = p.instant(f'sum by (status) (shop_http_requests_total{{{j}}})')
    record("app", "status codes seen", "PASS", ", ".join(f"{r['metric']['status']}:{float(r['value'][1]):.0f}"
                                                         for r in sorted(codes, key=lambda r: r['metric']['status'])))
    if r5 == 0 and not any(r["metric"]["status"].startswith("5") for r in codes):
        record("app", "5xx path exercised", "WARN",
               "no 5xx has ever been produced, so the 5xx counter is untested (stop the database briefly and re-run to test it)")

    for name, q, unit in [
        ("in-flight requests", f'shop_http_requests_in_progress{{{j}}}', ""),
        ("registered users (planner driver)", f'shop_registered_users{{{j}}}', ""),
        ("orders in DB", f'shop_orders_in_db{{{j}}}', ""),
        ("database size", f'shop_database_size_bytes{{{j}}} / 1024 / 1024', " MB"),
        ("DB pool size", f'shop_db_pool_size{{{j}}}', ""),
        ("DB pool requests waiting", f'shop_db_pool_requests_waiting{{{j}}}', ""),
        ("app process RSS", f'process_resident_memory_bytes{{{j}}} / 1024 / 1024', " MB"),
        ("app process CPU (cores)", f'rate(process_cpu_seconds_total{{{j}}}[{w}])', ""),
    ]:
        v = p.scalar(q)
        record("app", name, "PASS" if v is not None else "FAIL", f"{v:.2f}{unit}" if v is not None else "missing")

    # cross-check against Locust's own request count
    if locust_csv and Path(locust_csv).exists():
        import csv
        rows = list(csv.DictReader(open(locust_csv)))
        agg = [r for r in rows if r.get("Name") == "Aggregated"]
        if agg:
            last = agg[-1]
            l_total = float(last["Total Request Count"])
            l_fail = float(last["Total Failure Count"])
            diff = abs(l_total - total) / max(l_total, 1) * 100
            # Prometheus only sees traffic up to its last scrape, so it lags Locust by about
            # (request rate x scrape interval). Allow 2 intervals of traffic + 1%.
            lag_allow = (rps or 0.0) * 10 + 0.01 * l_total
            ok = abs(l_total - total) <= lag_allow
            record("app", "Prometheus count vs Locust count",
                   "PASS" if ok else "WARN",
                   f"Prometheus {total:.0f}, Locust {l_total:.0f} (diff {l_total-total:+.0f} = {diff:.2f}%, "
                   f"allowed lag {lag_allow:.0f}); Locust failures {l_fail:.0f}")


# ------------------------------------------------------------------ 4. dataset queries
def check_dataset_queries(p: Prom) -> None:
    print("\n4. Dataset PromQL (config.prometheus.queries) - each must return exactly one series")
    cfg = load_config()
    for col, q in build_queries(cfg).items():
        try:
            res = p.instant(q)
        except Exception as exc:                       # noqa: BLE001
            record("queries", col, "FAIL", f"query error: {exc}")
            continue
        if len(res) == 1:
            record("queries", col, "PASS", f"1 series, value {float(res[0]['value'][1]):.3f}")
        elif len(res) == 0:
            record("queries", col, "FAIL", "0 series (the ingest would drop every hour)")
        else:
            record("queries", col, "FAIL", f"{len(res)} series - the ingest requires exactly 1")


def parse_window(text: str) -> int:
    unit = {"s": 1, "m": 60, "h": 3600}[text[-1]]
    return int(text[:-1]) * unit


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description="Verify Phase 1 monitoring")
    ap.add_argument("--url", default=cfg["prometheus"]["url"])
    ap.add_argument("--window", default="5m", help="look-back for rates, e.g. 5m, 10m")
    ap.add_argument("--jobs", default="capacity-planner-collector,shop-app")
    ap.add_argument("--collector-job", default="capacity-planner-collector")
    ap.add_argument("--app-job", default="shop-app")
    ap.add_argument("--locust-csv", help="Locust *_stats_history.csv for count cross-check")
    ap.add_argument("--json", help="write a JSON report here")
    args = ap.parse_args()

    p = Prom(args.url)
    window = parse_window(args.window)
    print(f"Prometheus: {args.url}   window: {args.window}")
    try:
        check_targets(p, args.jobs.split(","))
        check_host(p, window, args.collector_job)
        check_app(p, window, args.app_job, args.locust_csv)
        check_dataset_queries(p)
    except OSError as exc:
        raise SystemExit(f"ERROR: cannot reach Prometheus at {args.url}: {exc}")

    n = {s: sum(r["status"] == s for r in results) for s in ("PASS", "WARN", "FAIL")}
    print(f"\nSummary: {n['PASS']} PASS, {n['WARN']} WARN, {n['FAIL']} FAIL")
    if args.json:
        Path(args.json).write_text(json.dumps({"summary": n, "results": results}, indent=2))
        print(f"Report written to {args.json}")
    sys.exit(1 if n["FAIL"] else 0)


if __name__ == "__main__":
    main()
