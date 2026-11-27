"""Record docs/images/demo.gif from the running demo page: a short captioned walkthrough.

Needs the server running (`make serve`) and Google Chrome. Playwright and Pillow are
recording tools only, so they are not project dependencies:

    uv run --with playwright --with pillow python scripts/record_demo.py
"""

from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import Page, sync_playwright
from playwright.sync_api import TimeoutError as PlaywrightTimeout

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
OUT = Path("docs/images/demo.gif")
WIDTH, HEIGHT, SCALE = 1280, 800, 0.78
SIZE = (int(WIDTH * SCALE), int(HEIGHT * SCALE))
BACKGROUND, INK, MUTED, ACCENT = (246, 245, 242), (22, 21, 15), (110, 107, 100), (31, 95, 191)

VISIBLE_IMAGES_LOADED = """() => Array.from(document.querySelectorAll('.card img')).every((img) => {
  const box = img.getBoundingClientRect();
  return box.bottom < 0 || box.top > innerHeight || (img.complete && img.naturalWidth > 0);
})"""


def font(size: int, weight: str = "Regular") -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in ("/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/Helvetica.ttc", "DejaVuSans.ttf"):
        with contextlib.suppress(OSError):
            face = ImageFont.truetype(path, size)
            with contextlib.suppress(OSError, ValueError):
                face.set_variation_by_name(weight)  # SF Pro is a variable font; others keep their weight
            return face
    return ImageFont.load_default()


class Recorder:
    """Collects frames from the page, with optional captions, plus drawn title cards."""

    def __init__(self, page: Page) -> None:
        self.page = page
        self.frames: list[tuple[Image.Image, int]] = []

    def snap(self, hold_ms: int, caption: str | None = None) -> None:
        image = Image.open(io.BytesIO(self.page.screenshot())).convert("RGB").resize(SIZE, Image.Resampling.LANCZOS)
        self.frames.append((with_caption(image, caption) if caption else image, hold_ms))

    def card(self, hold_ms: int, title: str, subtitle: str, stats: list[tuple[str, str]] = ()) -> None:
        self.frames.append((title_card(title, subtitle, stats), hold_ms))

    def type(self, text: str, caption: str) -> None:
        self.page.click("#q")
        self.page.fill("#q", "")
        for i in range(0, len(text), 2):
            self.page.type("#q", text[i : i + 2])
            self.snap(55, caption)

    def settle(self) -> None:
        """Wait until results are on screen and every product photo in view has loaded."""
        self.page.wait_for_selector(".card")
        self.page.wait_for_load_state("networkidle")
        with contextlib.suppress(PlaywrightTimeout):  # a missing photo should not stop the recording
            self.page.wait_for_function(VISIBLE_IMAGES_LOADED, timeout=10000)
        self.page.wait_for_timeout(300)

    def show_results(self) -> None:
        """Scroll so the 'We read' strip sits just under the header, with a full row of products below it."""
        self.page.evaluate(
            "window.scrollTo(0, document.querySelector('#toolbar').offsetTop"
            " - document.querySelector('.masthead').offsetHeight - 8)"
        )
        self.page.mouse.move(4, 4)  # park the pointer so no card shows a hover state
        self.page.wait_for_timeout(350)
        self.settle()

    def to_top(self) -> None:
        self.page.evaluate("window.scrollTo(0, 0)")
        self.page.wait_for_timeout(250)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        frames = [
            img.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
            for img, _ in self.frames
        ]
        frames[0].save(
            path,
            save_all=True,
            append_images=frames[1:],
            duration=[ms for _, ms in self.frames],
            loop=0,
            optimize=True,
            disposal=1,
        )
        print(f"Wrote {path}: {len(frames)} frames, {path.stat().st_size / 1e6:.1f} MB")


def with_caption(image: Image.Image, text: str) -> Image.Image:
    """A dark rounded caption near the bottom edge, like a subtitle."""
    image = image.copy()
    draw = ImageDraw.Draw(image)
    face = font(20, "Medium")
    left, top, right, bottom = draw.textbbox((0, 0), text, font=face)
    pad_x, pad_y = 22, 12
    w, h = right - left + 2 * pad_x, bottom - top + 2 * pad_y
    x, y = (image.width - w) // 2, image.height - h - 22
    draw.rounded_rectangle((x, y, x + w, y + h), radius=h // 2, fill=(24, 24, 22))
    draw.text((x + pad_x - left, y + pad_y - top), text, font=face, fill=(255, 255, 255))
    return image


def title_card(title: str, subtitle: str, stats: list[tuple[str, str]]) -> Image.Image:
    image = Image.new("RGB", SIZE, BACKGROUND)
    draw = ImageDraw.Draw(image)
    centre = SIZE[0] // 2
    top = SIZE[1] // 2 - (110 if stats else 50)
    draw.text((centre, top), title, font=font(44, "Semibold"), fill=INK, anchor="mm")
    draw.text((centre, top + 52), subtitle, font=font(22), fill=MUTED, anchor="mm")
    column = SIZE[0] // max(len(stats), 1)
    for i, (number, label) in enumerate(stats):
        x = column * i + column // 2
        draw.text((x, top + 160), number, font=font(58, "Bold"), fill=ACCENT, anchor="mm")
        draw.text((x, top + 212), label, font=font(19), fill=MUTED, anchor="mm")
    return image


def main() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": WIDTH, "height": HEIGHT}, color_scheme="light")
        rec = Recorder(page)
        rec.card(1800, "Semantic Fashion Search", "Describe what you need. Get what fits.")

        page.goto(URL)
        page.wait_for_function("document.querySelector('#count').textContent !== 'the'")
        ask = "Shoppers describe what they need, in their own words"
        rec.snap(900, ask)
        rec.type("Rain jacket for a 6-year-old under $40", ask)
        rec.snap(400, ask)

        page.keyboard.press("Enter")
        rec.settle()
        rec.show_results()
        rec.snap(2600, "It reads the budget and the age, and only shows products that fit both")

        page.click("[data-mode=compare]")
        rec.settle()
        rec.show_results()
        rec.snap(3800, "Keyword search finds socks and toys. This service finds rain jackets.")

        rec.to_top()
        page.click("text=What should I wear to a fall wedding as a guest?")
        rec.settle()
        rec.show_results()
        rec.snap(3000, "Occasions work too, with no product named at all")

        rec.to_top()
        page.click("[data-mode=single]")
        page.click("text=I need an outfit to go to the beach this summer")
        rec.settle()
        rec.show_results()
        rec.snap(2800, "Every result says why it was chosen")
        browser.close()

    rec.card(
        4200,
        "Measured on 32 test searches",
        "Against keyword search on the same catalog of 49,337 products",
        [
            ("100%", "good match in the top 3 (was 84%)"),
            ("97%", "budget and age respected (was 63%)"),
            ("3.6 ms", "per search, against a 1.5 s budget"),
        ],
    )
    rec.save(OUT)


if __name__ == "__main__":
    main()
