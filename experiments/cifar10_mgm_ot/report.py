"""Write a compact progress table from the author's MGM training logs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time


FIELDS = ("kimg", "epochs", "critic_loss", "generator_loss", "fid50k_full", "gpu_mem_gib")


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
            "critic_loss": mean(record, "Loss/critic"),
            "generator_loss": mean(record, "Loss/generator"),
            "fid50k_full": fid_by_kimg.get(kimg, ""),
            "gpu_mem_gib": mean(record, "Resources/peak_gpu_mem_gb"),
        })
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path, help="Defaults to RUN_DIR/progress.csv")
    parser.add_argument("--follow", action="store_true", help="Refresh until interrupted")
    parser.add_argument("--interval", type=int, default=30, help="Seconds between refreshes")
    args = parser.parse_args()
    if args.interval < 1:
        parser.error("--interval must be positive")
    output = args.output or args.run_dir / "progress.csv"
    last_reported = None
    try:
        while True:
            rows = progress_rows(args.run_dir)
            write_csv(output, rows)
            if rows and rows[-1] != last_reported:
                latest = rows[-1]
                print(f"{latest['kimg']:g} kimg ({latest['epochs']:g} epochs) "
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
