"""Show the same fixed-noise samples across MGM training snapshots."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw


def select_stages(run_dir: Path, count: int) -> list[Path]:
    snapshots = sorted(run_dir.glob("fakes_[0-9]*.png"))
    if count < 2 or len(snapshots) < count - 1:
        raise ValueError(f"Need at least {count - 1} snapshots for {count} stages")
    slots = count - 1
    chosen = [snapshots[round(i * (len(snapshots) - 1) / (slots - 1))]
              for i in range(slots)] if slots > 1 else [snapshots[-1]]
    initial = run_dir / "fakes_init.png"
    if not initial.is_file():
        raise FileNotFoundError(initial)
    return [initial, *chosen]


def make_plot(run_dir: Path, output: Path, rows: int, stages: int,
              indices: list[int] | None) -> None:
    paths = select_stages(run_dir, stages)
    images = [Image.open(path).convert("RGB") for path in paths]
    size = images[0].size
    if any(image.size != size for image in images) or size[0] % 32 or size[1] % 32:
        raise ValueError("Expected matching 32-by-32 tiled CIFAR-10 grids")
    columns = size[0] // 32
    tiles = columns * (size[1] // 32)
    if indices is None:
        indices = [round(i * (tiles - 1) / max(rows - 1, 1)) for i in range(rows)]
    if len(indices) != rows or any(index < 0 or index >= tiles for index in indices):
        raise ValueError(f"Expected {rows} tile indices between 0 and {tiles - 1}")

    scale = 4
    cell = 32 * scale
    margin = 12
    header = 28
    canvas = Image.new("RGB", (margin * 2 + stages * cell,
                               margin * 2 + header + rows * cell), "white")
    draw = ImageDraw.Draw(canvas)
    for column, (path, source) in enumerate(zip(paths, images)):
        name = "init" if column == 0 else f"{int(path.stem.split('_')[1]) / 1000:g} Mimg"
        draw.text((margin + column * cell + 4, margin + 4), name, fill="black")
        for row, index in enumerate(indices):
            left = (index % columns) * 32
            top = (index // columns) * 32
            tile = source.crop((left, top, left + 32, top + 32))
            tile = tile.resize((cell, cell), Image.Resampling.NEAREST)
            canvas.paste(tile, (margin + column * cell, margin + header + row * cell))
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rows", type=int, default=8)
    parser.add_argument("--stages", type=int, default=6)
    parser.add_argument("--indices", help="Comma-separated tile indices, one per row")
    args = parser.parse_args()
    if args.rows < 1:
        parser.error("--rows must be positive")
    indices = [int(value) for value in args.indices.split(",")] if args.indices else None
    output = args.output or args.run_dir / f"sample_progress_{args.stages}stages.png"
    make_plot(args.run_dir, output, args.rows, args.stages, indices)
    print(output)


if __name__ == "__main__":
    main()
