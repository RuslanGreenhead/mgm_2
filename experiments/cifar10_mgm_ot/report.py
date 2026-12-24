"""Write a compact progress table from the author's MGM training logs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    with path.open() as stream:
        for line in stream:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                break  # A writer may still be appending its last line.
    return records


def mean(record: dict, key: str) -> float | str:
    value = record.get(key)
    return value["mean"] if isinstance(value, dict) and "mean" in value else ""


def progress_rows(run_dir: Path) -> list[dict]:
    options_path = run_dir / "training_options.json"
    options = json.loads(options_path.read_text()) if options_path.exists() else {}
    critic_steps = int(options.get("critic_steps_per_G", 1))
    fid_by_kimg = {
        round(float(record["kimg"]), 3): record["fid50k_full"]
        for record in read_jsonl(run_dir / "metric-fid50k_full.jsonl")
    }
    rows = []
    for record in read_jsonl(run_dir / "stats.jsonl"):
        kimg = mean(record, "Progress/kimg")
        if kimg == "":
            continue
        kimg = round(float(kimg), 3)
        rows.append({
            "kimg": kimg,
            "epochs": round(kimg / 50, 3),
            "data_mimg": round(kimg * (critic_steps + 1) / 1000, 4),
            "data_passes": round(kimg * (critic_steps + 1) / 50, 3),
            "critic_loss": mean(record, "Loss/critic"),
            "generator_loss": mean(record, "Loss/generator"),
            "fid50k_full": fid_by_kimg.get(kimg, ""),
            "gpu_mem_gib": mean(record, "Resources/peak_gpu_mem_gb"),
        })
    return rows


def display(value: float | str) -> str:
    return f"{value:.5g}" if isinstance(value, (float, int)) else "-"


def write_log(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w") as stream:
        stream.write(f"{'kimg':>8} {'G passes':>8} {'data Mimg':>10} {'data passes':>11} "
                     f"{'critic':>12} {'generator':>12} "
                     f"{'FID-50K':>12} {'GPU GiB':>9}\n")
        for row in rows:
            stream.write(f"{row['kimg']:8.1f} {row['epochs']:8.2f} "
                         f"{row['data_mimg']:10.2f} {row['data_passes']:11.2f} "
                         f"{display(row['critic_loss']):>12} "
                         f"{display(row['generator_loss']):>12} "
                         f"{display(row['fid50k_full']):>12} "
                         f"{display(row['gpu_mem_gib']):>9}\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path, help="Defaults to RUN_DIR/progress.log")
    parser.add_argument("--follow", action="store_true", help="Refresh until interrupted")
    parser.add_argument("--interval", type=int, default=30, help="Seconds between refreshes")
    args = parser.parse_args()
    if args.interval < 1:
        parser.error("--interval must be positive")
    output = args.output or args.run_dir / "progress.log"
    last_reported = None
    try:
        while True:
            rows = progress_rows(args.run_dir)
            write_log(output, rows)
            if rows and rows[-1] != last_reported:
                latest = rows[-1]
                print(f"{latest['kimg']:g} kimg ({latest['epochs']:g} G passes, "
                      f"{latest['data_mimg']:g} Mimg total data) "
                      f"critic={latest['critic_loss']} generator={latest['generator_loss']} "
                      f"FID-50K={latest['fid50k_full'] or 'pending'}", flush=True)
                last_reported = latest
            elif not rows and last_reported is None:
                print("Waiting for training statistics", flush=True)
                last_reported = {}
            if not args.follow:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
