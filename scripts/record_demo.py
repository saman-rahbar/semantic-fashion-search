"""Record docs/images/demo.gif from the running demo page.

Needs the server running (`make serve`) and Google Chrome. Playwright and Pillow are
recording tools only, so they are not project dependencies:

    uv run --with playwright --with pillow python scripts/record_demo.py
"""

from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

from PIL import Image
from playwright.sync_api import Page, sync_playwright
from playwright.sync_api import TimeoutError as PlaywrightTimeout

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
OUT = Path("docs/images/demo.gif")
WIDTH, HEIGHT, SCALE = 1280, 800, 0.75

frames: list[tuple[Image.Image, int]] = []


def snap(page: Page, hold_ms: int) -> None:
    image = Image.open(io.BytesIO(page.screenshot()))
    image = image.resize((int(WIDTH * SCALE), int(HEIGHT * SCALE)), Image.Resampling.LANCZOS)
    frames.append((image.convert("RGB"), hold_ms))


VISIBLE_IMAGES_LOADED = """() => Array.from(document.querySelectorAll('.card img')).every((img) => {
  const box = img.getBoundingClientRect();
  const onScreen = box.bottom > 0 && box.top < innerHeight;
  return !onScreen || (img.complete && img.naturalWidth > 0);
})"""


def settle(page: Page) -> None:
    """Wait until results are on screen and every product photo in view has loaded."""
    page.wait_for_selector(".card")
    page.wait_for_load_state("networkidle")
    page.wait_for_timeout(250)
    with contextlib.suppress(PlaywrightTimeout):  # a missing product photo should not stop the recording
        page.wait_for_function(VISIBLE_IMAGES_LOADED, timeout=10000)
    page.wait_for_timeout(300)


def scroll(page: Page, dy: int) -> None:
    page.mouse.wheel(0, dy)
    page.wait_for_timeout(350)
    settle(page)


def type_slowly(page: Page, text: str) -> None:
    page.click("#q")
    page.fill("#q", "")
    for i in range(0, len(text), 3):
        page.type("#q", text[i : i + 3])
        snap(page, 70)


def main() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": WIDTH, "height": HEIGHT}, color_scheme="light")
        page.goto(URL)
        page.wait_for_function("document.querySelector('#count').textContent !== 'the'")
        snap(page, 1400)

        type_slowly(page, "Rain jacket for a 6-year-old under $40")
        snap(page, 500)
        page.keyboard.press("Enter")
        settle(page)
        scroll(page, 260)
        snap(page, 2600)

        page.mouse.wheel(0, -1000)
        page.check("#compare", force=True)
        settle(page)
        scroll(page, 300)
        snap(page, 3600)

        page.mouse.wheel(0, -1000)
        page.wait_for_timeout(200)
        page.click("text=What should I wear to a fall wedding as a guest?")
        settle(page)
        scroll(page, 300)
        snap(page, 3200)

        page.mouse.wheel(0, -1000)
        page.uncheck("#compare", force=True)
        page.wait_for_timeout(200)
        page.click("text=I need an outfit to go to the beach this summer")
        settle(page)
        scroll(page, 260)
        snap(page, 3000)
        browser.close()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    palette_frames = [
        img.quantize(colors=200, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for img, _ in frames
    ]
    palette_frames[0].save(
        OUT,
        save_all=True,
        append_images=palette_frames[1:],
        duration=[ms for _, ms in frames],
        loop=0,
        optimize=True,
        disposal=1,
    )
    print(f"Wrote {OUT} with {len(frames)} frames, {OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
