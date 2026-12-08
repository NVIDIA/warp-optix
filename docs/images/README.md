# Images

## Banner

The 2400×1984 banner has three rows separated by 12-pixel transparent gutters.
From the repository root, rebuild it from the lossless panel images in
[`teaser-sources/`](teaser-sources/) and export a smaller proof with:

```sh
uv run --no-project --with pillow python docs/images/generate_teaser.py --preview renders/teaser-preview.png
```

The compositor writes `docs/images/banner.webp` by default. Use `--output` for an
alternate WebP destination or `--chess renders/glass_chess.png` to try a fresh chess render.

- **Top row.** The parametric knot from `examples/example_clusters.py` uses 256
  grid clusters. A diagonal wipe combines the shaded surface and its cluster-ID
  pass, rendered from the same camera at 512 samples per pixel. The glass and
  gold chess set from `examples/scenes/chess.py` uses 8,192 samples per pixel.
- **Middle row.** *Glass of Water* by aXel ([CC0](https://creativecommons.org/publicdomain/zero/1.0/))
  uses a sphere light and 16,384 samples per pixel. *The Breakfast Room* by Wig42
  ([CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)) uses the procedural
  sky and sun, eight bounces, and 8,192 samples per pixel. Both panels are from the
  previous banner and depict scenes from [Benedikt Bitterli's rendering resources](https://benedikt-bitterli.me/resources/).
- **Bottom row.** The 20-ball material gallery uses DLSS Ray Reconstruction in
  DLAA mode. The gray and anthracite hairball uses 4,000 tapered Bézier strands
  rendered at 1,024 samples per pixel. The Cornell
  box uses path-traced lighting, rotated blocks, and a polished sphere. Its
  1216×1160 DLAA render is downsampled to the 608×580 corner panel.

## Examples

The other images show the examples in [`examples/`](../../examples/README.md):
`chess`, `hairball`, `arrowball`, `glass_chess`, `glass_of_water` and
`breakfast_room` are converged renders of `example_pathtracing.py` scenes
(4,096 to 8,192 spp); `raytracing`, `mixed_geometry`,
`curves` and `motion_blur` are the image outputs of the corresponding examples.
