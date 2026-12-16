# PRIMO: Panoramic Reconstruction with Integrated Microscopy-Specific Optimization

[![PyPI](https://img.shields.io/pypi/v/primo-stitch?cacheSeconds=3600)](https://pypi.org/project/primo-stitch/)
[![Python](https://img.shields.io/pypi/pyversions/primo-stitch)](https://pypi.org/project/primo-stitch/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

PRIMO is a modern method and Python library for stitching flat 2D panoramas
across imaging modalities, primarily microscopy. Available on PyPI as
[`primo-stitch`](https://pypi.org/project/primo-stitch/).

![Flow chart of the PRIMO method](github_images/PRIMO.png)
*Flow chart of the PRIMO method*

## Installation

### Desktop app

Use uv to install PRIMO 0.4.0 or later from PyPI. It downloads Python 3.12 if needed
and keeps PRIMO and its libraries in `.primo-env` under your home folder.
Stay online for the first launch and the first panorama so PRIMO can download the
desktop client and model weights.

<details>
<summary><strong>Windows (PowerShell)</strong></summary>

If you already have uv, skip this command. Otherwise, install it and open a new PowerShell window.

```powershell
winget install --id astral-sh.uv -e
```

Run these three commands once to create the environment, install the app, and add its desktop shortcut.

```powershell
uv venv --python 3.12 "$HOME\.primo-env"
uv pip install --python "$HOME\.primo-env\Scripts\python.exe" --torch-backend auto "primo-stitch[gui]>=0.4.0"
& "$HOME\.primo-env\Scripts\primo-shortcut.exe"
```

Double-click **PRIMO** on your desktop to open the app. You can use the same shortcut
for every launch. To recreate it, run just the last command.

</details>

<details>
<summary><strong>macOS (Apple Silicon)</strong></summary>

If you need uv, run its official installer and reopen your terminal. Other installation
methods are listed in the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/).

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Run these commands to install and launch PRIMO.

```bash
uv venv --python 3.12 "$HOME/.primo-env"
uv pip install --python "$HOME/.primo-env/bin/python" "primo-stitch[gui]>=0.4.0"
"$HOME/.primo-env/bin/primo-gui"
```

For later launches, run only the last line.

</details>

<details>
<summary><strong>Linux</strong></summary>

On Ubuntu, install the desktop libraries and file picker if missing.

```bash
sudo apt-get install libsecret-1-0 libegl1 libgles2 zenity
```

If you need uv, run its official installer and reopen your terminal.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Run these commands to install and launch PRIMO.

```bash
uv venv --python 3.12 "$HOME/.primo-env"
uv pip install --python "$HOME/.primo-env/bin/python" --torch-backend auto "primo-stitch[gui]>=0.4.0"
"$HOME/.primo-env/bin/primo-gui"
```

For later launches, run only the last line.

</details>

### Library and CLI

```bash
pip install primo-stitch
# or
uv pip install primo-stitch
```

- Python 3.10–3.14.
- Model weights are downloaded on the first run — internet access is required.

### PyTorch with or without GPU

On **Windows with a GPU**, install the CUDA build of PyTorch first:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
# or: uv pip install primo-stitch --torch-backend auto
```

On **Linux without a GPU**, the CPU build skips several GB of CUDA packages:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# or: uv pip install primo-stitch --torch-backend cpu
```

Other setups need nothing extra.

## What's new in 0.3.0

- Added the LoMa matcher; the default is now `xfeat>loma`.
- Improved alignment accuracy.

## Command-line usage

`primo-stitch` is the main entry point.

```bash
# minimal — stitch a folder of tiles into a panorama
primo-stitch --tile_dir path/to/tiles --output_file panorama.jpg

# advanced
primo-stitch \
  --tile_dir path/to/tiles \
  --output_file panorama.png \
  --matcher "xfeat>loma" \
  --device cuda:0 \
  --blending_mode full \
  --logfile run.log
```

Tile file names must carry the tile's grid position, as `R.C` or `rR_cC` anywhere in
the name (e.g. `r001_c002.png`): only tiles within two rows and two columns of each
other are matched.

By default tiles are matched with XFeat, and LoMa is called in only for the tiles
XFeat could not place (`--matcher "xfeat>loma"`). Any ladder `a>b>c` works the same
way, cheapest first.

### Options

| Flag | Default | Description |
|---|---|---|
| `--tile_dir` | *(required)* | Directory with the input tiles |
| `--output_file` | `panorama.jpg` | Output panorama path (extension may be adjusted, e.g. `.png` when alpha is saved) |
| `--cache_dir` | `.cache/` | Directory for intermediate results (created automatically, cleaned up after the run) |
| `--matcher` | `xfeat>loma` | a matcher (`xfeat`, `loma`, `efficient loftr`, `loftr`, ...) or a ladder `a>b>c`; `cascade` is the default ladder |
| `--device` | `cpu` | `cpu`, `cuda`, `cuda:0`, ... |
| `--blending_mode` | `full` | `collage` — fast paste-over, no correction; `mosaic` — photocorrection + hard seams, no blending; `full` — photocorrection + seams + multiband blending |
| `--inference_size` | matcher's own (`1` for XFeat) | Matcher input scale relative to the original (`0.25`, `0.5`, `1`, ...); for a ladder, applies to its first matcher |
| `--batch_size` | matcher's own (`1` for XFeat) | Matcher batch size (higher = faster, more memory); for a ladder, applies to its first matcher |
| `--save_alpha_channel` / `--no-save_alpha_channel` | off | Save the transparency channel; forces `.png` output in `full` mode |
| `--logfile` | *(none)* | Write a debug log to this file |

## Python API

```python
from primo import Matcher, Stitcher

matcher = Matcher(
    model=['xfeat', 'loma'],  # a ladder, as on the command line; or one name: 'xfeat', 'loma', ...
    device='cuda:0',          # or 'cpu'
)

# the alignment device is taken from the matcher
stitcher = Stitcher(
    matcher,
    blending_mode='full',     # 'collage' | 'mosaic' | 'full'
)

stitcher.stitch(
    input_dir='path/to/tiles',
    output_file='panorama.jpg',
)
```

`Matcher` and `Stitcher` expose additional keyword arguments (alignment,
photometric correction, blending) — see their signatures for the full set.

## Authors

- Gleb Nikolaev — Lomonosov Moscow State University
- Savelii Shashkov — Lomonosov Moscow State University
- Dmitriy Korshunov — Geological Institute of the Russian Academy of Sciences
- Andrey Krylov — Lomonosov Moscow State University
- Alexander Khvostikov (corresponding author) — Lomonosov Moscow State University

![Examples of panoramas built in different modalities with PRIMO](github_images/PanoMic.jpg)
*Examples of panoramas built in different modalities with the PRIMO method*

## Citation

A paper describing PRIMO is currently under review; full citation details
(venue, year, DOI) will be added once it is published. Until then, please
credit the authors:

```bibtex
@unpublished{primo,
  title  = {PRIMO: Panoramic Reconstruction with Integrated Microscopy-Specific Optimization},
  author = {Nikolaev, Gleb and Shashkov, Savelii and Korshunov, Dmitriy and Krylov, Andrey and Khvostikov, Alexander},
  year   = {2026},
  note   = {Manuscript under review}
}
```

## License

[Apache-2.0](LICENSE); bundled third-party components — see
[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
