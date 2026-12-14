"""Descriptive sensor trend plots (CLAUDE.md §37).

    python scripts/analyze_sensors.py
    python scripts/analyze_sensors.py --source real            # exclude simulated rows
    python scripts/analyze_sensors.py --start 2026-10-01 --end 2026-10-15

Writes reports/figures/sensor_trends.png (all variables) and one PNG per variable, plus
reports/tables/sensor_summary.csv. Plots are DESCRIPTIVE ONLY - they do not establish
any causal link between the environment and plant nutrient stress.
"""
import argparse
import sys

import _bootstrap  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from src.utils.config import ConfigError, load_config, resolve_path

PLOTS = [
    ("water_temp_c", "Water temperature (°C)"),
    ("air_temp_c", "Air temperature (°C)"),
    ("humidity_pct", "Relative humidity (%)"),
    ("ph", "pH"),
    ("tds_ppm", "TDS (ppm, approximate)"),
    ("water_level_cm", "Water level (cm)"),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--log", default=None, help="Sensor CSV (default logs/sensors/sensor_log.csv)")
    ap.add_argument("--source", choices=["all", "real", "simulated"], default="all")
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--out-dir", default=None, help="Figure directory (default reports/figures)")
    args = ap.parse_args()
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"ERROR: {exc}")
        return 1

    log_path = resolve_path(args.log or cfg["sensors"]["log_file"])
    if not log_path.exists():
        print(f"ERROR: sensor log not found: {log_path}\nRun run_system.py (or capture.py) to record sensor data.")
        return 1
    try:
        df = pd.read_csv(log_path, na_values=["NaN"])
    except (pd.errors.ParserError, PermissionError) as exc:
        print(f"ERROR: could not read {log_path}: {exc}")
        return 1
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    bad_ts = int(df["timestamp"].isna().sum())
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp")
    if args.source != "all":
        df = df[df["source"] == args.source]
    if args.start:
        df = df[df["timestamp"] >= pd.Timestamp(args.start)]
    if args.end:
        df = df[df["timestamp"] <= pd.Timestamp(args.end) + pd.Timedelta(days=1)]
    if df.empty:
        print("ERROR: no sensor rows match the selection.")
        return 1

    sources = sorted(df["source"].dropna().unique())
    simulated = "simulated" in sources
    tag = " — contains SIMULATED data" if simulated else ""
    fig_dir = resolve_path(args.out_dir or cfg["reports"]["figures_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(len(PLOTS), 1, figsize=(10, 2.1 * len(PLOTS)), sharex=True)
    for ax, (col, label) in zip(axes, PLOTS):
        for src, style in (("real", "-"), ("simulated", ":")):
            part = df[df["source"] == src]
            if len(part) and part[col].notna().any():
                ax.plot(part["timestamp"], part[col], style, lw=1, label=src)
        ax.set_ylabel(label, fontsize=8)
        ax.grid(alpha=0.3)
        if df[col].notna().sum() == 0:
            ax.text(0.5, 0.5, "no valid readings", transform=ax.transAxes, ha="center", color="grey")
    axes[0].legend(fontsize=8, loc="upper right")
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    fig.autofmt_xdate()
    fig.suptitle(f"Hydroponic sensor trends (descriptive){tag}", fontsize=11)
    fig.tight_layout()
    fig.savefig(fig_dir / "sensor_trends.png", dpi=150)
    plt.close(fig)

    for col, label in PLOTS:
        fig, ax = plt.subplots(figsize=(8, 3))
        for src in sources:
            part = df[df["source"] == src]
            ax.plot(part["timestamp"], part[col], lw=1, label=src)
        ax.set_title(f"{label} vs time{tag}", fontsize=10)
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(fig_dir / f"sensor_{col}.png", dpi=130)
        plt.close(fig)

    cols = [c for c, _ in PLOTS] + ["pressure_hpa"]
    summary = df.groupby("source")[cols].agg(["count", "mean", "std", "min", "max"]).T
    tables = fig_dir if args.out_dir else resolve_path(cfg["reports"]["tables_dir"])
    tables.mkdir(parents=True, exist_ok=True)
    summary.to_csv(tables / "sensor_summary.csv")

    print(f"Rows analysed: {len(df)} ({', '.join(f'{s}={int((df.source == s).sum())}' for s in sources)})"
          f" from {df.timestamp.min()} to {df.timestamp.max()}")
    if bad_ts:
        print(f"WARNING: {bad_ts} row(s) with invalid timestamps were ignored.")
    print(f"Missing values per variable:\n{df[cols].isna().sum().to_string()}")
    if simulated:
        print("NOTE: the selection includes SIMULATED rows. Use --source real for research figures.")
    print(f"Figures: {fig_dir / 'sensor_trends.png'} (+ one per variable)\nSummary: {tables / 'sensor_summary.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
