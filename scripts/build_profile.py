"""Build the profile's self-contained SVGs. No web fonts or network requests."""
import argparse
from base64 import b64encode
from math import cos, sin, tau
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from xml.sax.saxutils import escape

from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

from build_banner import Face, path

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent / "assets"
BLUE, INK, PAPER = "#243cf0", "#161615", "#f8f7f2"


def fonts(site):
    modules = site / "node_modules"
    # HarfBuzz and fontTools need the same static instance for exact placement.
    with TemporaryDirectory() as directory:
        bold = Path(directory) / "Geist.ttf"
        italic = Path(directory) / "InstrumentSerif.ttf"
        geist = modules / "geist/dist/fonts/geist-sans"
        font = TTFont(geist / "Geist-Variable.ttf")
        instantiateVariableFont(font, {"wght": 570}).save(bold)
        font = TTFont(modules / "@fontsource/instrument-serif/files/instrument-serif-latin-400-italic.woff")
        font.flavor = None
        font.save(italic)
        return Face(bold), Face(italic), Face("JetBrainsMono-Medium.ttf")


def text(face, words, size, x, y, tracking=0, color=INK):
    return path(face.outline(words, size, x, y, tracking)[0], color)


def save(name, w, h, title, body, bg=None, radius=18):
    if bg:
        body = f"""<defs><clipPath id="edge"><rect width="{w}" height="{h}" rx="{radius}"/></clipPath></defs>
<g clip-path="url(#edge)"><rect width="{w}" height="{h}" fill="{bg}"/>
{body}
</g>"""
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-labelledby="title">
<title id="title">{escape(title)}</title>
{body}
</svg>
"""
    (ASSETS / f"{name}.svg").write_text(svg, encoding="utf-8")


def asterisk(x, y, size, color=BLUE):
    spokes = "".join(f'<path d="M0 -12V12" transform="rotate({a})"/>' for a in range(0, 180, 30))
    return f'<g transform="translate({x} {y}) scale({size/24})" stroke="{color}" stroke-width="3"><g class="spin">{spokes}</g></g>'


def arrow(x, y, size, color):
    return (f'<path transform="translate({x} {y}) scale({size/16})" d="M0 16L16 0M2 0H16V14" '
            f'fill="none" stroke="{color}" stroke-width="2.2"/>')


def header(sans, serif, mono):
    art = b64encode((HERE / "astronaut.webp").read_bytes()).decode("ascii")
    command = 'git commit -m "one small step"'
    save("profile", 1200, 480, f"Kushal Yadav — Designer & developer. {command}", f"""
<style>
  @media (prefers-reduced-motion: no-preference) {{
    .spin {{ animation: turn 36s linear infinite }}
    .cursor {{ animation: blink 1.2s steps(2, jump-none) infinite }}
    .orbit {{ animation: drift 8s ease-in-out infinite }}
    @keyframes turn {{ to {{ transform: rotate(360deg) }} }}
    @keyframes blink {{ to {{ opacity: 0 }} }}
    @keyframes drift {{ 50% {{ transform: translateY(-7px) }} }}
  }}
</style>
<g class="orbit" style="mix-blend-mode:multiply">
  <image x="-15" y="28" width="654" height="436" style="filter:contrast(1.035)" xlink:href="data:image/webp;base64,{art}"/>
</g>
{asterisk(649, 68, 30)}
{text(mono, 'DESIGNER & DEVELOPER', 18, 681, 75, .095)}
{text(sans, 'Kushal', 143, 625, 215, -.066)}
{text(serif, 'Yadav.', 153, 630, 342, -.023, BLUE)}
{text(mono, '>', 26, 634, 413, color=BLUE)}
{text(mono, command, 23, 665, 413, -.01)}
<rect class="cursor" x="1081" y="393" width="10" height="24" fill="{BLUE}"/>""", PAPER)


def links(sans):
    for name in ["Portfolio", "Email", "LinkedIn", "Instagram", "X"]:
        letters, advance = sans.outline(name, 15, 16, 24, -.025)
        width = round(advance) + 51
        primary = name == "Portfolio"
        bg = BLUE if primary else PAPER
        fill = "white" if primary else INK
        save("link-" + name.lower(), width, 37, name, f"""
<rect width="{width-1}" height="36" x=".5" y=".5" rx="18" fill="{bg}" stroke="{BLUE if primary else '#d5d5d0'}"/>
{path(letters, fill)}
{arrow(width-26, 14, 9, 'white' if primary else BLUE)}""")


def heading(sans, serif, name, first, second):
    for theme, ink, accent in [("light", INK, BLUE), ("dark", PAPER, "#91a7ff")]:
        a, width = sans.outline(first, 35, 35, 37, -.055)
        b, tail = serif.outline(second, 39, 42 + width, 37, -.023)
        save(f"{name}-{theme}", round(48 + width + tail), 48, first + " " + second,
             asterisk(12, 25, 21, accent) + path(a, ink) + path(b, accent))


def stars(rng, count, start, height):
    flecks = []
    for i in range(count):
        x, y = rng.randint(start, 1199), rng.randint(0, height)
        if i % 19 == 0:
            flecks.append(f'<path transform="translate({x} {y})" d="M0 -8L1 -1 7 0 1 1 0 8 -1 1 -7 0 -1 -1Z"/>')
        else:
            flecks.append(f'<circle cx="{x}" cy="{y}" r="{rng.uniform(.4, 1.6):.1f}" opacity="{rng.uniform(.2,.85):.1f}"/>')
    return '<g fill="white">' + ''.join(flecks) + '</g>'


def midnight(sans, serif, mono):
    # Slivers of moonlight break into shorter strokes across the lake.
    rng = Random(1)
    reflection = []
    for _ in range(360):
        y = rng.randrange(148, 262)
        x = round(rng.gauss(862, 26 + (y - 148) * .6))
        size = rng.randrange(2, 40)
        reflection.append(f'<path d="M{x} {y}h{size}" opacity="{rng.uniform(.1,.75):.2f}"/>')
    save("void", 1200, 260, "1am void — FastAPI and WebSockets", f"""
<defs>
  <radialGradient id="night" cx="73%" cy="59%" r="58%" gradientTransform="translate(0 -1.77) scale(1 4)">
    <stop stop-color="#7597ff"/><stop offset=".19" stop-color="#243cf0"/>
    <stop offset=".53" stop-color="#101753"/><stop offset="1" stop-color="#07091f"/>
  </radialGradient>
  <linearGradient id="lake" x2="0" y2="1"><stop stop-color="#243cf0"/><stop offset="1" stop-color="#080b24"/></linearGradient>
  <linearGradient id="shade"><stop offset=".24" stop-color="#07091f"/><stop offset=".64" stop-color="#07091f" stop-opacity="0"/></linearGradient>
</defs>
<rect width="1200" height="260" fill="url(#night)"/>
{stars(rng, 175, 320, 143)}
<circle cx="870" cy="110" r="49" fill="#fffbe5"/>
<path fill="url(#lake)" d="M0 146H1200V260H0Z"/>
<g stroke="#fcf7ef" stroke-width="1.35">{''.join(reflection)}</g>
<path fill="#0a1143" d="M360 98L512 65 560 86 608 75 665 114 694 107 782 145 806 149H360ZM970 149L1030 125 1047 128 1125 77 1177 83 1200 68V149Z"/>
<path fill="#060922" d="M324 91L500 99 543 115 573 111 629 142 722 157 747 168 556 178 737 213 630 260H0V90ZM1200 96L1150 115 1113 111 1059 145 992 163 1098 171 1052 189 1117 195 984 238 973 260H1200Z"/>
<rect width="1200" height="260" fill="url(#shade)"/>
{text(mono, '01  /  FASTAPI + WEBSOCKETS', 23, 55, 75, .06, '#bdcbff')}
{text(sans, '1am', 97, 48, 190, -.055, PAPER)}
{text(serif, 'void', 111, 245, 190, -.02, '#aec1ff')}
{arrow(446, 125, 32, PAPER)}""", "#07091f")


def signal(sans, serif, mono):
    # A stack of offset waveform contours receding into a tunnel.
    rings = []
    for i in range(64):
        t = i / 63
        pts = []
        for j in range(144):
            a = j * tau / 144
            r = (20 + 304 * t**1.6) * (1 + .115 * sin(5*a + 7*t) + .09*cos(3*a - 5*t))
            x = 971 + 80*t + r * 1.06*cos(a)
            y = 130 + r*.79*sin(a)
            pts.append(f"{x:.1f},{y:.1f}")
        rings.append(f'<polygon points="{" ".join(pts)}" stroke-width="{1.2 + t:.1f}"/>')
    save("signal", 1200, 260, "The Rabbit Hole — Canvas and Web Audio", f"""
<g fill="none" stroke="{BLUE}">{''.join(rings)}</g>
<circle cx="971" cy="130" r="17" fill="{INK}"/>
{text(mono, '02  /  CANVAS + WEB AUDIO', 23, 55, 75, .06, BLUE)}
{text(sans, 'The Rabbit', 89, 51, 189, -.06)}
{text(serif, 'Hole', 102, 480, 189, -.02, BLUE)}
{arrow(662, 128, 30, INK)}""", PAPER)


def contact(sans, serif, mono):
    save("hello", 1200, 170, "Say hello — kushalyadavx0l@gmail.com", f"""
{stars(Random(5), 72, 890, 170)}
<g transform="rotate(-21 1050 85)" stroke="#becaff" fill="none">
  <ellipse cx="1050" cy="85" rx="196" ry="48" stroke-dasharray="3 6" stroke-width="2"/>
  <ellipse cx="1050" cy="85" rx="241" ry="64"/>
</g>
<circle cx="1050" cy="85" r="46" fill="{PAPER}"/>
{arrow(1034, 69, 32, BLUE)}
{text(sans, 'Say', 78, 52, 108, -.06, PAPER)}
{text(serif, 'hello.', 88, 192, 108, -.02, PAPER)}
{text(mono, 'kushalyadavx0l@gmail.com', 26, 455, 95, -.02, PAPER)}""", BLUE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("portfolio", type=Path, help="Path to my-website after npm ci")
    args = parser.parse_args()
    faces = fonts(args.portfolio.resolve())
    header(*faces)
    links(faces[0])
    heading(*faces[:2], "work", "Selected", "work.")
    heading(*faces[:2], "more", "Side", "quests.")
    midnight(*faces)
    signal(*faces)
    contact(*faces)
