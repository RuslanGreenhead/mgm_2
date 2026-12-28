"""Make fixed-index argmax grids across warmup or joint-training checkpoints."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from rmgm.discrete_cifar10.geometry import decode
from experiments.discrete_cifar10.sampling import indexed_noise, load_generator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    parser.add_argument("--indices", required=True,
                        help="Comma-separated sample indices; the same indices appear in every column")
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--save-images", action="store_true",
                        help="Also save each decoded 32x32 RGB image as a separate PNG")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    indices = [int(value.strip()) for value in args.indices.split(",")]
    if not indices or len(set(indices)) != len(indices) or min(indices) < 0:
        parser.error("Provide distinct nonnegative image indices")
    if args.seed < 0 or args.scale < 1:
        parser.error("seed must be nonnegative and scale must be positive")
    device = torch.device(args.device)
    cell, margin, header, label_width = 32 * args.scale, 12, 36, 74
    canvas = Image.new("RGB", (margin * 2 + label_width + len(args.checkpoints) * cell,
                               margin * 2 + header + len(indices) * cell), "white")
    draw = ImageDraw.Draw(canvas)
    metadata = {"seed": args.seed, "indices": indices, "latent": "numpy-pcg64-seedsequence",
                "checkpoints": []}
    noise = indexed_noise(args.seed, indices, device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.save_images:
        individual = args.out.with_suffix("")
        individual.mkdir(parents=True, exist_ok=True)
    for column, checkpoint in enumerate(args.checkpoints):
        model, kind, step = load_generator(checkpoint, device)
        title = f"{kind} {step}"
        draw.text((margin + label_width + column * cell + 2, margin + 4), title,
                  fill="black")
        with torch.no_grad():
            images = decode(model(noise)).cpu().numpy()
        for row, index in enumerate(indices):
            image = Image.fromarray(images[row].transpose(1, 2, 0), "RGB")
            y = margin + header + row * cell
            if column == 0:
                draw.text((margin + 4, y + cell // 2), str(index), fill="black")
            canvas.paste(image.resize((cell, cell), Image.Resampling.NEAREST),
                         (margin + label_width + column * cell, y))
            if args.save_images:
                image.save(individual / f"column{column:02d}_index{index:07d}.png")
        metadata["checkpoints"].append({"path": str(checkpoint.resolve()),
                                        "kind": kind, "step": step})
    canvas.save(args.out)
    args.out.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(args.out)


if __name__ == "__main__":
    main()
