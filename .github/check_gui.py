"""Exercise the installed desktop client and real stitching worker on Metal tiles."""
import asyncio
import os
import shutil
import tempfile
import traceback
from importlib.metadata import entry_points, version
from pathlib import Path
from unittest.mock import AsyncMock, patch

import flet as ft
from PIL import Image, ImageStat
from primo.gui import app


def controls(root):
    yield root
    for child in getattr(root, "controls", []):
        yield from controls(child)
    if isinstance(getattr(root, "content", None), ft.Control):
        yield from controls(root.content)


async def exercise(page, root):
    import torch

    assert page.title == "PRIMO" and not page.web
    items = list(controls(page.controls[0]))
    device, = [c for c in items if isinstance(c, ft.Dropdown) and c.label == "Device"]
    matcher, = [c for c in items if isinstance(c, ft.Dropdown) and c.label == "Matcher"]
    browse, = [c for c in items if isinstance(c, ft.FilledButton) and c.content == "Choose tile folder"]
    replace, = [c for c in items if isinstance(c, ft.TextButton) and c.icon == ft.Icons.CHEVRON_LEFT]
    stitch, = [c for c in items if isinstance(c, ft.FilledButton) and c.content == "Stitch"]
    devices = [o.key for o in device.options]
    expected = ["cpu", *(f"cuda:{i}" for i in range(torch.cuda.device_count()))]
    if torch.backends.mps.is_available():
        expected.append("mps")
    print("PRIMO", version("primo-stitch"), "PyTorch", torch.__version__, "devices", devices)
    assert not device.disabled and devices == expected, (devices, expected)
    assert app._load_prefs()["setup"]["devices"] == devices
    assert {o.key for o in matcher.options} == {"xfeat", "loma", "cascade"}
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
            print("Tested devices:", ", ".join(devices), file=summary)
            for backend in ("cuda", "mps"):
                if not any(d.startswith(backend) for d in devices):
                    print(f"\n{backend.upper()} unavailable on this runner, untested.", file=summary)
            print(file=summary)
    paths = sorted(Path("examples/metal_series").glob("*.tiff"))
    assert len(paths) == 9

    for target in devices:
        device.value = target
        device.on_select(None)
        for model in ("cascade", "xfeat", "loma"):
            inputs = paths if model == "cascade" else paths[:2]
            folder = root / f"{target.replace(':', '-')}-{model}"
            folder.mkdir()
            for path in inputs:
                shutil.copyfile(path, folder / path.name)
            print(f"Stitching {len(inputs)} tiles on {target} with {model}")
            matcher.value = model
            matcher.on_select(None)
            # Only the OS picker is substituted. Flet, device detection and the worker run normally.
            with patch.object(ft.FilePicker, "get_directory_path", AsyncMock(return_value=str(folder))):
                picker = browse if browse.visible else replace
                assert picker.visible and not picker.disabled
                await picker.on_click(None)
            assert stitch.visible and not stitch.disabled
            await asyncio.wait_for(stitch.on_click(None), timeout=600)
            output = root / f"{folder.name}_panorama.jpg"
            if output.with_suffix(".log").exists():
                print(output.with_suffix(".log").read_text(encoding="utf-8", errors="replace"))
            assert any(isinstance(c, ft.Text) and c.visible and c.value == "Panorama ready" for c in items)
            with Image.open(output) as image:
                print("Panorama", image.size)
                assert max(ImageStat.Stat(image.convert("RGB")).stddev) > 5
                if model == "cascade":
                    assert abs(image.width - 3151) < 32 and abs(image.height - 2354) < 24
                else:
                    with Image.open(inputs[0]) as tile:
                        assert image.width > tile.width * 1.3
            if "GITHUB_STEP_SUMMARY" in os.environ:
                with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
                    print(f"- {target}, {model}, {len(inputs)} tiles passed", file=summary)


def main():
    original = app.main
    passed = False

    async def check(page, prefs, environment):
        nonlocal passed
        try:
            await original(page, {"lang": "en"}, environment)
            await exercise(page, root)
            passed = True
        except Exception:
            traceback.print_exc()
        finally:
            await page.window.destroy()

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        with patch.object(app, "PREFS", root / "gui.json"), patch.object(app, "main", check):
            entry_points(group="console_scripts")["primo-gui"].load()()
    assert passed, "Desktop client did not complete the stitching checks"


if __name__ == "__main__":
    main()
