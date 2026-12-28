"""Infrastructure metrics collector (Phase 2).

Samples the host with psutil, exposes the values as Prometheus gauges, and
optionally appends every sample to a CSV file (a real historical dataset).

Run from the project root:
    python -m monitoring.collector                 # exporter on :8000/metrics
    python -m monitoring.collector --once          # print one sample and exit
    python -m monitoring.collector --simulate-rps  # fake request-rate gauge

Metric names follow the project document:
    cpu_usage_percent, memory_usage_percent, memory_usage_gb, storage_used_gb,
    network_in_mb, network_out_mb, requests_per_second, database_size_gb,
    disk_usage_percent, disk_read_mb, disk_write_mb
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import time
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path

import psutil

from config import load_config, resolve_path

GB = 1024**3
MB = 1024**2


@dataclass
class MetricsSnapshot:
    timestamp: str
    cpu_usage_percent: float
    memory_usage_percent: float
    memory_usage_gb: float
    storage_used_gb: float
    network_in_mb: float        # MB received since the previous sample
    network_out_mb: float       # MB sent since the previous sample
    network_mbps: float         # combined in+out throughput, megabits per second
    requests_per_second: float
    database_size_gb: float
    # added in Phase 1 (real workload integration); defaults keep old callers working
    disk_usage_percent: float = 0.0
    disk_read_mb: float = 0.0   # MB read from disk since the previous sample
    disk_write_mb: float = 0.0  # MB written to disk since the previous sample

    @classmethod
    def columns(cls) -> list[str]:
        return [f.name for f in fields(cls)]


def path_size_gb(path: str | Path | None) -> float:
    """Size of a file or folder in GB. 0.0 if path is unset or missing."""
    if not path:
        return 0.0
    p = Path(path)
    if not p.exists():
        return 0.0
    if p.is_file():
        return p.stat().st_size / GB
    total = 0
    for root, _dirs, files in os.walk(p):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                continue
    return total / GB


class SystemSampler:
    """Takes successive snapshots and computes network rates between them."""

    def __init__(
        self,
        storage_path: str = "/",
        database_path: str | None = None,
        simulate_rps: bool = False,
    ) -> None:
        self.storage_path = storage_path
        self.database_path = database_path
        self.simulate_rps = simulate_rps
        self._last_net = psutil.net_io_counters()
        self._last_disk = psutil.disk_io_counters()   # None on some containers / OSes
        self._last_time = time.monotonic()
        # prime cpu_percent so the first real call is meaningful
        psutil.cpu_percent(interval=None)

    def _simulated_rps(self) -> float:
        # smooth day-like wave: 20..60 rps, purely for demos without a real app
        t = time.time()
        return 40 + 20 * math.sin(2 * math.pi * t / 600)

    def sample(self) -> MetricsSnapshot:
        now = time.monotonic()
        net = psutil.net_io_counters()
        elapsed = max(now - self._last_time, 1e-6)

        d_in = max(net.bytes_recv - self._last_net.bytes_recv, 0)
        d_out = max(net.bytes_sent - self._last_net.bytes_sent, 0)
        self._last_net, self._last_time = net, now

        disk_io = psutil.disk_io_counters()
        d_read = d_write = 0
        if disk_io is not None and self._last_disk is not None:
            d_read = max(disk_io.read_bytes - self._last_disk.read_bytes, 0)
            d_write = max(disk_io.write_bytes - self._last_disk.write_bytes, 0)
        self._last_disk = disk_io

        mem = psutil.virtual_memory()
        disk = psutil.disk_usage(self.storage_path)

        return MetricsSnapshot(
            timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            cpu_usage_percent=psutil.cpu_percent(interval=None),
            memory_usage_percent=mem.percent,
            memory_usage_gb=round(mem.used / GB, 3),
            storage_used_gb=round(disk.used / GB, 3),
            network_in_mb=round(d_in / MB, 4),
            network_out_mb=round(d_out / MB, 4),
            network_mbps=round(((d_in + d_out) * 8 / 1e6) / elapsed, 4),
            requests_per_second=round(self._simulated_rps(), 2) if self.simulate_rps else 0.0,
            database_size_gb=round(path_size_gb(self.database_path), 4),
            disk_usage_percent=round(disk.percent, 2),
            disk_read_mb=round(d_read / MB, 4),
            disk_write_mb=round(d_write / MB, 4),
        )


def append_csv(snapshot: MetricsSnapshot, csv_path: Path) -> None:
    """Append one snapshot to a CSV file, writing the header if new."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if csv_path.exists() and csv_path.stat().st_size > 0:
        with open(csv_path, "r", encoding="utf-8") as fh:
            header = fh.readline().strip().split(",")
        if header != MetricsSnapshot.columns():
            # older file with different columns: keep it, start a fresh one
            csv_path.rename(csv_path.with_suffix(".old.csv"))
    is_new = not csv_path.exists() or csv_path.stat().st_size == 0
    with open(csv_path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=MetricsSnapshot.columns())
        if is_new:
            writer.writeheader()
        writer.writerow(asdict(snapshot))


def run_exporter(
    sampler: SystemSampler,
    port: int,
    interval: float,
    csv_path: Path | None,
) -> None:
    """Serve /metrics for Prometheus and loop forever, sampling every `interval` s."""
    from prometheus_client import Gauge, start_http_server

    gauges = {
        name: Gauge(name, f"Infrastructure metric: {name}")
        for name in MetricsSnapshot.columns()
        if name != "timestamp"
    }
    start_http_server(port)
    print(f"Exporter running -> http://localhost:{port}/metrics  (Ctrl+C to stop)")
    if csv_path:
        print(f"Logging samples to {csv_path}")

    while True:
        time.sleep(interval)
        snap = sampler.sample()
        for name, gauge in gauges.items():
            gauge.set(getattr(snap, name))
        if csv_path:
            append_csv(snap, csv_path)


def main() -> None:
    cfg = load_config()["monitoring"]
    parser = argparse.ArgumentParser(description="Infrastructure metrics collector")
    parser.add_argument("--port", type=int, default=cfg["exporter_port"])
    parser.add_argument("--interval", type=float, default=cfg["scrape_interval_seconds"])
    parser.add_argument("--once", action="store_true", help="print one sample and exit")
    parser.add_argument("--no-csv", action="store_true", help="do not log to CSV")
    parser.add_argument("--simulate-rps", action="store_true",
                        help="emit a fake requests_per_second gauge")
    args = parser.parse_args()

    sampler = SystemSampler(
        storage_path=cfg["storage_path"],
        database_path=cfg["database_path"],
        simulate_rps=args.simulate_rps,
    )

    if args.once:
        time.sleep(1.0)  # give cpu/network counters a window to measure
        for key, value in asdict(sampler.sample()).items():
            print(f"{key:24s} {value}")
        return

    csv_path = None if args.no_csv else resolve_path(cfg["live_metrics_csv"])
    try:
        run_exporter(sampler, args.port, args.interval, csv_path)
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
