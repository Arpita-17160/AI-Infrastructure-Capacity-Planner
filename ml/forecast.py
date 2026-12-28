"""Forecast the infrastructure impact of a new feature.

    python -m ml.forecast --feature "Real-time Chat" --growth 10 --requests 1000 --users 10000

Trains the models automatically the first time (or when --retrain is given).
"""
from __future__ import annotations

import argparse
import warnings

from config import load_config
from ml.dataset_generator import load_historical
from ml.forecaster import ResourceForecaster, models_dir, train_from_config
from ml.workload import FeatureInput, predict_workload

REPORT_MONTHS = (1, 3, 6, 8, 12)


def run_forecast(feature: FeatureInput, cfg: dict | None = None, forecaster: ResourceForecaster | None = None):
    """Workload prediction followed by resource forecasting. Returns (workload, forecast)."""
    cfg = cfg or load_config()
    hist = load_historical()
    fc = forecaster or ResourceForecaster.load(models_dir(cfg))
    workload = predict_workload(feature, cfg, hist)
    forecast = fc.forecast(workload, current_users=feature.current_users)
    return workload, forecast


def format_report(feature: FeatureInput, forecast, cfg: dict) -> str:
    infra = cfg["infrastructure"]
    lines = [
        f"Feature: {feature.feature_name}   growth {feature.user_growth_pct:g}%/month   "
        f"{feature.requests_per_day:g} req/day ({feature.requests_scope})",
        f"Current capacity: {infra['cpu_cores']} cores | {infra['ram_gb']} GB RAM | "
        f"{infra['storage_gb']} GB storage | {infra['network_mbps']} Mbps network",
        "",
        f"{'Month':>5} {'Users':>8} {'CPU peak':>9} {'RAM peak':>9} {'Storage':>9} {'Network':>10} {'Cost/mo':>9}",
    ]
    rows = forecast[forecast["month"].isin(REPORT_MONTHS)]
    for _, r in rows.iterrows():
        lines.append(
            f"{int(r['month']):>5} {int(r['users']):>8,} {r['cpu_peak_percent']:>8.0f}% "
            f"{r['ram_peak_gb']:>7.1f}GB {r['storage_gb']:>7.0f}GB {r['network_peak_mbps']:>7.0f}Mbps "
            f"{'$' + format(int(r['cost_usd']), ','):>9}"
        )
    if "cpu_peak_percent_lower" in forecast.columns:
        cov = forecast.attrs.get("interval_coverage", 0.9)
        lines += ["", f"{cov:.0%} prediction interval (model error only; excludes uncertainty in the growth assumption)",
                  f"{'Month':>5} {'CPU peak %':>14} {'RAM peak GB':>15} {'Storage GB':>15} {'Network Mbps':>17}"]
        for _, r in rows.iterrows():
            lines.append(
                f"{int(r['month']):>5} {r['cpu_peak_percent_lower']:>6.0f}-{r['cpu_peak_percent_upper']:<6.0f} "
                f"{r['ram_peak_gb_lower']:>7.1f}-{r['ram_peak_gb_upper']:<7.1f} "
                f"{r['storage_gb_lower']:>7.0f}-{r['storage_gb_upper']:<7.0f} "
                f"{r['network_peak_mbps_lower']:>8.0f}-{r['network_peak_mbps_upper']:<8.0f}")
    used = forecast.attrs.get("models_used", {})
    lines += ["", "Models used: " + ", ".join(f"{k.split('_')[0]}={v}" for k, v in used.items())]
    for note in forecast.attrs.get("notes", []):
        lines.append(f"Note: {note}")
    lines.append("For bottlenecks and recommendations run: python -m ml.analyze")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Forecast infrastructure impact of a feature")
    parser.add_argument("--feature", default="Real-time Chat")
    parser.add_argument("--growth", type=float, default=10.0, help="monthly user growth, %%")
    parser.add_argument("--requests", type=float, default=1000.0)
    parser.add_argument("--users", type=int, default=10_000)
    parser.add_argument("--messages", type=float, default=None)
    parser.add_argument("--scope", choices=["per_user", "total"], default="per_user")
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()

    warnings.filterwarnings("ignore")
    cfg = load_config()

    fc = None
    if args.retrain or not (models_dir(cfg) / "forecaster.joblib").exists():
        print("Training models ...")
        fc = train_from_config(cfg)
        fc.save(models_dir(cfg))

    feature = FeatureInput(
        feature_name=args.feature,
        user_growth_pct=args.growth,
        requests_per_day=args.requests,
        current_users=args.users,
        messages_per_day=args.messages,
        requests_scope=args.scope,
    )
    _, forecast = run_forecast(feature, cfg, fc)
    print(format_report(feature, forecast, cfg))


if __name__ == "__main__":
    main()
