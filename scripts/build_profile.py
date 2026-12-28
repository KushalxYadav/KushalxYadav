"""Build the GitHub profile header using the portfolio's artwork and type."""
import argparse
from base64 import b64encode
from pathlib import Path
from tempfile import TemporaryDirectory

from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

from build_banner import Face, path

ROOT = Path(__file__).resolve().parent.parent
BLUE, INK = "#243cf0", "#161615"


def lettering(modules):
    # Give HarfBuzz static, unpacked faces so the glyph metrics match the outlines.
    with TemporaryDirectory() as directory:
        bold = Path(directory) / "Geist.ttf"
        italic = Path(directory) / "InstrumentSerif.ttf"
        geist = modules / "geist/dist/fonts/geist-sans"
        font = TTFont(geist / "Geist-Variable.ttf")
        instantiateVariableFont(font, {"wght": 570}).save(bold)
        font = TTFont(modules / "@fontsource/instrument-serif/files/instrument-serif-latin-400-italic.woff")
        font.flavor = None
        font.save(italic)

        def line(face, text, size, x, y, tracking, color):
            outline, _ = Face(face).outline(text, size, x, y, tracking)
            return path(outline, color)

        return "\n".join([
            line("JetBrainsMono-Medium.ttf", "DESIGNER & DEVELOPER", 17, 101, 75, .09, INK),
            line(bold, "Kushal", 144, 52, 219, -.066, INK),
            line(italic, "Yadav.", 157, 54, 353, -.023, BLUE),
            line(geist / "Geist-Regular.ttf", "I was going to keep it simple.", 27, 61, 421, -.02, INK),
        ])


def build(site):
    art = b64encode((site / "public/prints/horizon.webp").read_bytes()).decode("ascii")
    spokes = "".join(f'<path d="M0 -14V14" transform="rotate({a})"/>' for a in range(0, 180, 30))
    return f"""<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 1200 480" width="1200" height="480" role="img" aria-labelledby="title desc">
<title id="title">Kushal Yadav — Designer &amp; developer</title>
<desc id="desc">I was going to keep it simple. A hiker looks up at a black hole above the mountains.</desc>
<style>
  @media (prefers-reduced-motion: no-preference) {{
    .spin {{ animation: turn 36s linear infinite }}
    .spark {{ animation: glint 4s ease-in-out infinite }}
    @keyframes turn {{ to {{ transform: rotate(360deg) }} }}
    @keyframes glint {{ 0%,100% {{ opacity: .15; transform: scale(.35) }} 45% {{ opacity: 1; transform: scale(1) }} }}
  }}
</style>
<defs>
  <rect id="paper" width="1200" height="480" rx="18"/>
  <clipPath id="trim"><use xlink:href="#paper"/></clipPath>
  <path id="star" d="M0 -12 1.5 -1.5 12 0 1.5 1.5 0 12 -1.5 1.5 -12 0 -1.5 -1.5Z" fill="{BLUE}"/>
</defs>
<g clip-path="url(#trim)">
  <use xlink:href="#paper" fill="#f8f7f2"/>
  <image x="471" y="4" width="708" height="472" style="mix-blend-mode:multiply;filter:contrast(1.035)" xlink:href="data:image/webp;base64,{art}"/>
  <g transform="translate(564 61)"><use xlink:href="#star" class="spark"/></g>
  <g transform="translate(1030 207)"><use xlink:href="#star" class="spark" style="animation-delay:-1s"/></g>
  <g transform="translate(945 32) scale(.65)"><use xlink:href="#star" class="spark" style="animation-delay:-2s"/></g>
  <g transform="translate(76 69)" stroke="{BLUE}" stroke-width="3.6"><g class="spin">{spokes}</g></g>
  {lettering(site / "node_modules")}
</g>
</svg>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("portfolio", type=Path, help="Path to my-website after npm ci")
    args = parser.parse_args()
    (ROOT / "assets/profile.svg").write_text(build(args.portfolio.resolve()), encoding="utf-8")
