"""Full capacity analysis for a new feature.

    python -m ml.analyze --feature "Real-time Chat" --growth 10 --requests 1000 --users 10000
    python -m ml.analyze --scope total --weight 0.3      # lighter feature requests
    python -m ml.analyze --json                          # what the API will return
"""
from __future__ import annotations

import argparse
import json
import warnings

from config import load_config
from ml.pipeline import AnalysisResult, get_forecaster, run_full_analysis
from ml.workload import FeatureInput

REPORT_MONTHS = (1, 3, 6, 8, 12)
FLAG = {"ok": " ", "warning": "~", "critical": "!", "exceeded": "X"}
PRIORITY_TAG = {"high": "HIGH  ", "medium": "MEDIUM", "low": "LOW   "}


def _flag(row, key: str) -> str:
    return FLAG[row[f"{key}_status"]]


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    """Right-aligned plain-text table."""
    widths = [max(len(header[i]), *(len(r[i]) for r in rows)) for i in range(len(header))]
    fmt = lambda cells: "  ".join(c.rjust(w) for c, w in zip(cells, widths))
    return [fmt(header)] + [fmt(r) for r in rows]


def format_report(result: AnalysisResult, all_months: bool = False) -> str:
    f = result.feature
    cap = result.capacity
    L: list[str] = []
    bar = "=" * 78

    L += [bar, f"CAPACITY ANALYSIS: {f.feature_name}", bar,
          f"Growth {f.user_growth_pct:g}%/month | {f.requests_per_day:g} requests/day "
          f"({f.requests_scope.replace('_', '-')}) | {f.current_users:,} users today", ""]

    # --- current infrastructure
    L.append("CURRENT INFRASTRUCTURE (peak usage today vs capacity)")
    for r in cap.resources.values():
        L.append(f"  {r.label:<8} {r.current_amount:>8,.1f} / {r.capacity:>7,.0f} {r.unit:<6} "
                 f"{r.current_util_pct:>4.0f}%  [{r.current_status}]")
    L.append("")

    # --- forecast table
    L.append("FORECAST  (usage, and % of current capacity; ~ warning, ! critical, X exceeds capacity)")
    tl = cap.timeline.set_index("month")
    users = dict(zip(result.workload["month"], result.workload["users"]))
    fc = result.forecast.set_index("month")
    months = list(fc.index) if all_months else [m for m in REPORT_MONTHS if m in fc.index]
    rows = []
    for m in months:
        t = tl.loc[m]
        rows.append([
            str(m), f"{users[m]:,}",
            f"{t['cpu_util_pct']:.0f}%{_flag(t, 'cpu')}",
            f"{fc.loc[m, 'ram_peak_gb']:.1f} GB {t['ram_util_pct']:.0f}%{_flag(t, 'ram')}",
            f"{fc.loc[m, 'storage_gb']:.0f} GB {t['storage_util_pct']:.0f}%{_flag(t, 'storage')}",
            f"{fc.loc[m, 'network_peak_mbps']:,.0f} Mbps {t['network_util_pct']:.0f}%{_flag(t, 'network')}",
        ])
    L += ["  " + line for line in _table(["Month", "Users", "CPU", "RAM", "Storage", "Network"], rows)]
    L.append(f"  Cost/month: ${fc['cost_usd'].iloc[0]:,.0f} (Month 1) -> ${fc['cost_usd'].iloc[-1]:,.0f} "
             f"(Month {int(fc.index[-1])}), usage-based; excludes the cost of the upgrades below")
    L.append("")

    # --- bottlenecks / headline
    L.append(("[!] " if result.summary["status"] in ("critical", "exceeded") else "[i] ")
             + result.summary["headline"])
    for b in result.bottlenecks:
        L.append(f"  - [{b['severity'].upper():<8}] {b['message']}")
    L.append("")

    # --- recommendations
    L.append("RECOMMENDED ACTIONS")
    for i, rec in enumerate(result.recommendations, 1):
        L.append(f"  {i}. [{PRIORITY_TAG[rec.priority]}] {rec.action}")
        L.append(f"       Why: {rec.reason}")
        if rec.start_by_month is not None:
            when = "now" if rec.start_by_month == 0 else f"Month {rec.start_by_month}"
            L.append(f"       Start by: {when}")
    L.append("")

    # --- provenance
    used = ", ".join(f"{k.replace('_peak', '').split('_')[0]}={v}" for k, v in result.models_used.items())
    L.append(f"Models used: {used}")
    for n in result.notes:
        L.append(f"Note: {n}")
    a = result.assumptions
    L.append(f"Assumptions: feature request weight {a['feature_request_weight']:g}; "
             f"traffic grows {a['traffic_growth_factor']:.1f}x; forecasts are demand (not capped at capacity).")
    return "\n".join(L)


def main() -> None:
    p = argparse.ArgumentParser(description="Full capacity analysis for a new feature")
    p.add_argument("--feature", default="Real-time Chat")
    p.add_argument("--growth", type=float, default=10.0, help="monthly user growth, %%")
    p.add_argument("--requests", type=float, default=1000.0)
    p.add_argument("--users", type=int, default=10_000)
    p.add_argument("--messages", type=float, default=None)
    p.add_argument("--scope", choices=["per_user", "total"], default="per_user")
    p.add_argument("--weight", type=float, default=None,
                   help="cost of a new-feature request relative to an existing one (default from config)")
    p.add_argument("--all-months", action="store_true")
    p.add_argument("--json", action="store_true", help="print the API-style JSON instead")
    p.add_argument("--retrain", action="store_true")
    args = p.parse_args()

    warnings.filterwarnings("ignore")
    cfg = load_config()
    if args.weight is not None:
        cfg["workload"]["feature_request_weight"] = args.weight

    feature = FeatureInput(
        feature_name=args.feature, user_growth_pct=args.growth, requests_per_day=args.requests,
        current_users=args.users, messages_per_day=args.messages, requests_scope=args.scope,
    )
    fc = get_forecaster(cfg, retrain=args.retrain)
    result = run_full_analysis(feature, cfg, forecaster=fc)

    if args.json:
        print(json.dumps(result.to_dict(), indent=2, allow_nan=False))
    else:
        print(format_report(result, args.all_months))


if __name__ == "__main__":
    main()
