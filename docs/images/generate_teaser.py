# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compose the README teaser from the saved scene renders using Pillow."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

IMAGES = Path(__file__).resolve().parent
WIDTH = 2400
GAP = 12
TOP_HEIGHT = 800
ROW_HEIGHT = 580


def compose(sources: Path, chess: Path | None = None) -> Image.Image:
    def load(name):
        with Image.open(sources / f"{name}.webp") as image:
            return image.convert("RGB")

    middle = TOP_HEIGHT + GAP
    bottom = middle + ROW_HEIGHT + GAP
    canvas = Image.new("RGBA", (WIDTH, bottom + ROW_HEIGHT))

    def place(image, x, y, width, height, center=(0.5, 0.5)):
        tile = ImageOps.fit(image, (width, height), Image.Resampling.LANCZOS, centering=center)
        canvas.paste(tile, (x, y))

    knot = load("knot-shaded")
    clusters = load("knot-clusters")
    if knot.size != clusters.size:
        raise ValueError("The shaded and cluster-ID knot passes must use the same camera and dimensions.")
    w, h = knot.size
    mask = Image.new("L", (w, h))
    ImageDraw.Draw(mask).polygon([(0, 0), (int(0.33 * w), 0), (int(0.67 * w), h), (0, h)], fill=255)
    knot.paste(clusters, (0, 0), mask)
    place(knot, 0, 0, 872, TOP_HEIGHT)
    with Image.open(chess or sources / "glass-chess.webp") as image:
        place(image.convert("RGB"), 872 + GAP, 0, WIDTH - 872 - GAP, TOP_HEIGHT, (0.5, 0.38))

    place(load("water"), 0, middle, 1060, ROW_HEIGHT, (0.51, 0.5))
    place(load("breakfast"), 1060 + GAP, middle, WIDTH - 1060 - GAP, ROW_HEIGHT)

    gallery = load("materials").crop((320, 160, 2400, 1330))
    hair = load("hairball").crop((495, 60, 1389, 830))
    place(gallery, 0, bottom, 1160, ROW_HEIGHT)
    place(hair, 1160 + GAP, bottom, WIDTH - 1160 - 608 - 2 * GAP, ROW_HEIGHT)
    place(load("cornell"), WIDTH - 608, bottom, 608, ROW_HEIGHT)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=IMAGES / "teaser-sources")
    parser.add_argument("--chess", type=Path, help="Override the saved chess render with a new screenshot.")
    parser.add_argument("--output", type=Path, default=IMAGES / "banner.webp")
    parser.add_argument("--preview", type=Path, help="Also save a 1280-pixel-wide PNG proof.")
    args = parser.parse_args()
    canvas = compose(args.sources, args.chess)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output, format="WEBP", quality=94, method=6, exact=True)
    if args.preview:
        alpha = canvas.getchannel("A")
        canvas.thumbnail((1280, 1600), Image.Resampling.LANCZOS)
        canvas.putalpha(alpha.resize(canvas.size, Image.Resampling.NEAREST))
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(args.preview, format="PNG")


if __name__ == "__main__":
    main()
