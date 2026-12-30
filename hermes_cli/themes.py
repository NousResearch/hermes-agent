"""Generative dashboard themes for Hermes (``/theme``).

Turns a prompt, mood board, or screenshot into a full dashboard theme — light and
dark palettes, typography, layout, an animated wallpaper, syntax/terminal colors —
writes it to ``~/.hermes/dashboard-themes/<slug>.yaml`` and applies it in one click
by setting ``dashboard.theme`` in config.

The generator is deterministic (same prompt + seed → same theme) so themes are
reproducible and shareable. When Pillow is available an image path can feed the
palette; otherwise the prompt's mood keywords do the work.

Schema notes: the dashboard supports a single ``palette`` today. This module emits
``palettes.light`` / ``palettes.dark`` plus ``mode``; the web backend and provider
learn to read them (see ``_normalise_theme_definition`` and ``ThemeProvider``).
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

import yaml

from hermes_constants import get_hermes_home

THEMES_DIRNAME = "dashboard-themes"
SHARE_PREFIX = "hermestheme1."
MAX_PROMPT_CHARS = 400
MAX_CUSTOM_CSS_CHARS = 32 * 1024

# Mood keywords -> (hue, saturation, accent lightness, font hint, radius, density).
_MOOD_MAP: tuple[tuple[tuple[str, ...], int, float, float, str, str, str], ...] = (
    (("sunset", "orange", "warm", "amber", "cocoa", "coffee", "earth", "autumn"), 18, 0.78, 0.58, "sans", "1rem", "comfortable"),
    (("ocean", "blue", "aquatic", "sea", "lagoon", "arctic"), 205, 0.72, 0.55, "sans", "0.75rem", "comfortable"),
    (("forest", "green", "nature", "moss", "sage", "pine", "leaf"), 145, 0.55, 0.48, "sans", "0.75rem", "comfortable"),
    (("rose", "pink", "love", "blossom", "candy", "flamingo"), 340, 0.72, 0.62, "rounded", "1rem", "spacious"),
    (("grape", "purple", "violet", "lilac", "orchid"), 265, 0.62, 0.60, "sans", "1rem", "comfortable"),
    (("mono", "monochrome", "neutral", "gray", "grey", "minimal", "clean", "graphite"), 220, 0.10, 0.55, "mono", "0.25rem", "compact"),
    (("midnight", "navy", "night", "dark", "noir", "slate"), 230, 0.45, 0.42, "sans", "0.75rem", "comfortable"),
    (("candy", "pastel", "soft", "bubblegum", "mint", "lilac"), 320, 0.55, 0.72, "rounded", "1.25rem", "spacious"),
    (("neon", "electric", "cyber", "synth", "glow"), 285, 0.90, 0.60, "sans", "0.5rem", "compact"),
    (("serif", "elegant", "editorial", "brand", "classic", "literary"), 280, 0.18, 0.55, "serif", "0.5rem", "comfortable"),
)
_DEFAULT_MOOD = (205, 0.55, 0.55, "sans", "0.75rem", "comfortable")

_SANS = 'system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif'
_SANS_ROUNDED = '"Nunito", "Quicksand", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'
_SANS_SERIF = 'Georgia, "Iowan Old Style", "Times New Roman", serif'
_MONO = 'ui-monospace, "SF Mono", "Cascadia Mono", Menlo, Consolas, monospace'


# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------

def _hex_to_rgb(value: str) -> tuple[int, int, int]:
    value = value.strip().lstrip("#")
    if len(value) == 3:
        value = "".join(ch * 2 for ch in value)
    if len(value) != 6:
        raise ValueError(f"not a hex colour: {value!r}")
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


def _rgb_to_hex(rgb: Iterable[int]) -> str:
    r, g, b = (max(0, min(255, int(round(c)))) for c in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def _mix(a: str, b: str, t: float) -> str:
    """Mix two hex colours; t=0 returns a, t=1 returns b."""
    ta = max(0.0, min(1.0, t))
    ar, ag, ab = _hex_to_rgb(a)
    br, bg, bb = _hex_to_rgb(b)
    return _rgb_to_hex(
        (ar + (br - ar) * ta, ag + (bg - ag) * ta, ab + (bb - ab) * ta)
    )


def _luminance(hex_color: str) -> float:
    r, g, b = (_hex_to_rgb(hex_color)[i] / 255 for i in range(3))

    def lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)


def _contrast(a: str, b: str) -> float:
    la, lb = _luminance(a), _luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def _hsl(h: float, s: float, l: float) -> str:
    """HSL (h 0-360, s/l 0-1) -> #rrggbb."""
    import colorsys

    r, g, b = colorsys.hls_to_rgb((h % 360) / 360.0, max(0.0, min(1.0, l)), max(0.0, min(1.0, s)))
    return _rgb_to_hex((r * 255, g * 255, b * 255))


def _ink_for(bg: str) -> str:
    return "#10131a" if _contrast("#10131a", bg) >= _contrast("#ffffff", bg) else "#ffffff"


def _ensure_contrast(bg: str, fg: str, target: float = 7.0) -> str:
    """Nudge fg toward white/black until it clears ``target`` contrast against bg."""
    if _contrast(bg, fg) >= target:
        return fg
    # Try escalating toward each extreme, then bisect.
    best = fg
    best_score = _contrast(bg, fg)
    for extreme in ("#ffffff", "#10131a"):
        for t in (i / 20 for i in range(1, 21)):
            candidate = _mix(fg, extreme, t)
            score = _contrast(bg, candidate)
            if score > best_score:
                best, best_score = candidate, score
        if best_score >= target:
            break
    if best_score < target:
        # Last resort: pure ink/white chosen by luminance.
        best = _ink_for(bg)
    return best


def _layer(hex_color: str, alpha: float = 1.0) -> dict[str, Any]:
    return {"hex": hex_color, "alpha": max(0.0, min(1.0, alpha))}


# ---------------------------------------------------------------------------
# Prompt parsing
# ---------------------------------------------------------------------------

def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:48].strip("-") or "theme"


def _mood(prompt: str) -> tuple[int, float, float, str, str, str]:
    lowered = prompt.lower()
    for keywords, hue, sat, light, font_hint, radius, density in _MOOD_MAP:
        if any(keyword in lowered for keyword in keywords):
            return hue, sat, light, font_hint, radius, density
    return _DEFAULT_MOOD


def _explicit_mode(prompt: str) -> Optional[str]:
    lowered = prompt.lower()
    if re.search(r"\b(dark|night|midnight|dracula)\b", lowered) and not re.search(
        r"\b(light|day|cream|pastel|paper)\b", lowered
    ):
        return "dark"
    if re.search(r"\b(light|day|cream|paper|pastel|pale)\b", lowered) and not re.search(
        r"\b(dark|night|midnight)\b", lowered
    ):
        return "light"
    return None


def _image_palette(path: str) -> Optional[tuple[float, float, float, float]]:
    """Return (hue, saturation, value, mean_luminance) from an image's dominant colours."""
    try:
        from PIL import Image
    except Exception:
        return None
    try:
        with Image.open(path) as img:
            img = img.convert("RGB")
            img.thumbnail((120, 120))
            quantized = img.quantize(colors=6, method=Image.MEDIANCUT)
            palette = quantized.getpalette() or []
            counts = quantized.getcolors() or []
            if not counts:
                return None
            counts.sort(reverse=True)
            total = sum(count for _, count in counts)
            hue_acc = sat_acc = val_acc = lum_acc = 0.0
            used = 0
            for count, index in counts[:5]:
                r, g, b = palette[index * 3 : index * 3 + 3]
                maxc, minc = max(r, g, b), min(r, g, b)
                delta = maxc - minc
                if maxc == 0:
                    hue = 0.0
                elif maxc == r:
                    hue = ((g - b) / delta) % 6
                elif maxc == g:
                    hue = (b - r) / delta + 2
                else:
                    hue = (r - g) / delta + 4
                hue *= 60
                sat = 0 if maxc == 0 else delta / maxc
                val = maxc / 255
                hue_acc += hue * count
                sat_acc += sat * count
                val_acc += val * count
                lum_acc += _luminance(_rgb_to_hex((r, g, b))) * count
                used += count
            if not used:
                return None
            return (
                hue_acc / used,
                sat_acc / used,
                val_acc / used,
                lum_acc / used,
            )
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Theme construction
# ---------------------------------------------------------------------------

def _palette_pair(hue: float, sat: float, accent_light: float, mode_hint: Optional[str]) -> dict[str, dict[str, Any]]:
    """Build matched light/dark palettes with accessible text."""
    # Tinted canvases: keep saturation low so the accent stays the loudest thing.
    dark_bg = _hsl(hue, max(0.12, sat * 0.35), 0.075)
    dark_bg = _mix(dark_bg, "#0b0d12", 0.25)
    light_bg = _hsl(hue, max(0.08, sat * 0.22), 0.975)
    light_bg = _mix(light_bg, "#ffffff", 0.35)

    dark_fg = _hsl(hue, max(0.06, sat * 0.18), 0.955)
    dark_fg = _ensure_contrast(dark_bg, dark_fg, 7.0)
    light_fg = _hsl(hue, max(0.10, sat * 0.30), 0.16)
    light_fg = _ensure_contrast(light_bg, light_fg, 7.0)

    accent_dark = _hsl(hue, min(0.95, sat + 0.10), accent_light)
    accent_light = _hsl(hue, min(0.95, sat + 0.08), max(0.38, accent_light - 0.18))

    def palette(bg: str, fg: str, accent: str) -> dict[str, Any]:
        return {
            "background": _layer(bg),
            "midground": _layer(fg),
            "foreground": _layer("#ffffff", 0.0),
            "warmGlow": accent,
            "noiseOpacity": 0.06 if bg == light_bg else 0.085,
        }

    dark = palette(dark_bg, dark_fg, accent_dark)
    light = palette(light_bg, light_fg, accent_light)
    return {"dark": dark, "light": light}


def _syntax_colors(bg: str, fg: str, accent: str) -> dict[str, str]:
    comment = _mix(bg, fg, 0.55)
    return {
        "background": bg,
        "foreground": fg,
        "comment": comment,
        "keyword": accent,
        "string": _hsl(_hue_of(accent) + 130, 0.55, 0.62 if _luminance(bg) < 0.4 else 0.32),
        "number": _hsl(_hue_of(accent) + 35, 0.75, 0.62 if _luminance(bg) < 0.4 else 0.35),
        "function": _hsl(_hue_of(accent) + 210, 0.60, 0.70 if _luminance(bg) < 0.4 else 0.38),
        "variable": fg,
        "operator": accent,
        "punctuation": _mix(bg, fg, 0.75),
    }


def _hue_of(hex_color: str) -> float:
    r, g, b = (_hex_to_rgb(hex_color)[i] / 255 for i in range(3))
    import colorsys

    return colorsys.rgb_to_hls(r, g, b)[0] * 360


def _wallpaper_css(bg: str, accent: str, hue: float) -> str:
    c1 = _mix(bg, accent, 0.18)
    c2 = _mix(bg, _hsl(hue + 45, 0.55, 0.35), 0.22)
    c3 = _mix(bg, accent, 0.08)
    return (
        "@keyframes hermewall-drift{\n"
        "0%{background-position:0% 50%}50%{background-position:100% 50%}100%{background-position:0% 50%}\n"
        "}\n"
        "body{background-image:linear-gradient(135deg,"
        f"{c1} 0%,{c2} 45%,{c3} 100%);background-size:200% 200%;"
        "animation:hermewall-drift 30s ease-in-out infinite}\n"
        "@media (prefers-reduced-motion: reduce){"
        "body{animation:none;background-position:0% 50%}}\n"
    )


def _typography(font_hint: str) -> dict[str, str]:
    if font_hint == "rounded":
        font_sans = _SANS_ROUNDED
    elif font_hint == "serif":
        font_sans = _SANS_SERIF
    elif font_hint == "mono":
        font_sans = _MONO
    else:
        font_sans = _SANS
    return {
        "fontSans": font_sans,
        "fontMono": _MONO,
        "baseSize": "16px",
        "lineHeight": "1.6",
        "letterSpacing": "-0.01em",
    }


def _color_overrides(bg: str, fg: str, accent: str) -> dict[str, str]:
    return {
        "primary": accent,
        "primaryForeground": _ink_for(accent),
        "secondary": _mix(bg, accent, 0.18),
        "secondaryForeground": fg,
        "muted": _mix(bg, fg, 0.88),
        "mutedForeground": _mix(bg, fg, 0.62),
        "accent": _mix(bg, accent, 0.35),
        "accentForeground": fg,
        "destructive": _hsl(_hue_of(accent) + 15, 0.75, 0.52),
        "destructiveForeground": "#ffffff",
        "success": _hsl(145, 0.55, 0.45),
        "successForeground": "#ffffff",
        "warning": _hsl(38, 0.90, 0.55),
        "warningForeground": "#10131a",
        "border": _mix(bg, fg, 0.16),
        "ring": accent,
    }


def generate_theme(
    prompt: str,
    *,
    mode: str = "auto",
    image: Optional[str] = None,
    seed: Optional[int] = None,
    wallpaper: bool = True,
    name: Optional[str] = None,
) -> dict[str, Any]:
    """Build a normalised theme dict from ``prompt`` (and optional screenshot path)."""
    clean = " ".join((prompt or "").split())[:MAX_PROMPT_CHARS]
    if not clean:
        raise ValueError("prompt must not be empty")
    if mode not in {"auto", "light", "dark"}:
        raise ValueError("mode must be one of: auto, light, dark")

    image_stats = _image_palette(image) if image else None
    hue, sat, accent_light, font_hint, radius, density = _mood(clean)
    if image_stats is not None:
        image_hue, image_sat, image_val, image_lum = image_stats
        # Keep the prompt's intent but pull the palette toward the screenshot.
        hue = (hue + image_hue) / 2
        sat = max(0.18, min(0.95, (sat + image_sat) / 2))
        accent_light = max(0.42, min(0.72, (accent_light + image_val) / 2))
        if mode == "auto":
            mode = "dark" if image_lum < 0.45 else "light"

    if mode == "auto":
        mode = _explicit_mode(clean) or "dark"

    palettes = _palette_pair(hue, sat, accent_light, mode)
    # If the user asked for a fixed side, generate that side from the same seed.
    if mode == "light":
        palettes = {"light": palettes["light"], "dark": palettes["dark"]}
    elif mode == "dark":
        palettes = {"dark": palettes["dark"], "light": palettes["light"]}

    dark_bg = palettes["dark"]["background"]["hex"]
    dark_fg = palettes["dark"]["midground"]["hex"]
    light_bg = palettes["light"]["background"]["hex"]
    light_fg = palettes["light"]["midground"]["hex"]
    accent_dark = palettes["dark"]["warmGlow"]
    accent_light = palettes["light"]["warmGlow"]

    theme_name = name or _slugify(clean)
    theme: dict[str, Any] = {
        "name": theme_name,
        "label": " ".join(clean.split()[:6]).title() or theme_name.title(),
        "description": f"Generated from: {clean}",
        "prompt": clean,
        "source": "screenshot" if image else "prompt",
        "mode": mode,
        "palettes": palettes,
        "typography": _typography(font_hint),
        "layout": {"radius": radius, "density": density},
        "colorOverrides": _color_overrides(dark_bg, dark_fg, accent_dark),
        "seriesColors": {
            "inputTokenAccent": accent_dark,
            "outputTokenAccent": _hsl(hue + 150, 0.55, 0.60),
        },
        "syntax": _syntax_colors(dark_bg, dark_fg, accent_dark),
        "syntaxLight": _syntax_colors(light_bg, light_fg, accent_light),
        "terminal": {
            "background": dark_bg,
            "foreground": dark_fg,
            **_syntax_colors(dark_bg, dark_fg, accent_dark),
        },
        "terminalBackground": dark_bg,
        "terminalForeground": dark_fg,
        "customCSS": _wallpaper_css(dark_bg, accent_dark, hue) if wallpaper else "",
        "generatedBy": "hermes /theme",
    }
    if seed is not None:
        theme["seed"] = seed
    return theme


# ---------------------------------------------------------------------------
# Persistence / apply / share
# ---------------------------------------------------------------------------

def themes_dir(home: Optional[Path] = None) -> Path:
    return (home or get_hermes_home()) / THEMES_DIRNAME


def _theme_path(name: str, home: Optional[Path] = None) -> Path:
    safe = _slugify(name)
    return themes_dir(home) / f"{safe}.yaml"


def write_theme(theme: Mapping[str, Any], home: Optional[Path] = None) -> Path:
    """Persist a theme dict to ``~/.hermes/dashboard-themes/<name>.yaml``."""
    directory = themes_dir(home)
    directory.mkdir(parents=True, exist_ok=True)
    data = dict(theme)
    data.setdefault("name", _slugify(str(data.get("name", "theme"))))
    path = _theme_path(str(data["name"]), home)
    path.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=1000),
        encoding="utf-8",
    )
    return path


def load_theme(name: str, home: Optional[Path] = None) -> dict[str, Any]:
    path = _theme_path(name, home)
    if not path.is_file():
        raise FileNotFoundError(f"no theme named {name!r} in {themes_dir(home)}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data.get("name"):
        raise ValueError(f"{path} is not a valid Hermes theme")
    return data


def list_themes(home: Optional[Path] = None) -> list[dict[str, Any]]:
    directory = themes_dir(home)
    if not directory.is_dir():
        return []
    themes: list[dict[str, Any]] = []
    for path in sorted(directory.glob("*.yaml")):
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and data.get("name"):
            themes.append(data)
    return themes


def apply_theme(name: str, home: Optional[Path] = None) -> str:
    """Set ``dashboard.theme`` so the dashboard (and next boot) uses ``name``."""
    from hermes_cli.config import load_config, save_config

    load_theme(name, home)  # fail fast on unknown names
    config = load_config()
    dashboard = config.get("dashboard")
    if not isinstance(dashboard, dict):
        dashboard = {}
        config["dashboard"] = dashboard
    dashboard["theme"] = name
    save_config(config)
    return name


def delete_theme(name: str, home: Optional[Path] = None) -> bool:
    path = _theme_path(name, home)
    if not path.is_file():
        return False
    path.unlink()
    current = None
    try:
        from hermes_cli.config import cfg_get, load_config

        current = cfg_get(load_config(), "dashboard", "theme", default="default")
    except Exception:
        current = None
    if current == _slugify(name):
        try:
            apply_theme("default", home)
        except Exception:
            pass
    return True


# --- share codes -------------------------------------------------------------

def _share_payload(theme: Mapping[str, Any]) -> str:
    return base64.urlsafe_b64encode(
        json.dumps(dict(theme), sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).decode("ascii").rstrip("=")


def share_code(theme: Mapping[str, Any]) -> str:
    return SHARE_PREFIX + _share_payload(theme)


def parse_share_code(code: str) -> dict[str, Any]:
    code = (code or "").strip()
    if not code.startswith(SHARE_PREFIX):
        raise ValueError("not a Hermes theme share code")
    padded = code[len(SHARE_PREFIX) :].rstrip("=")
    padded += "=" * (-len(padded) % 4)
    data = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")))
    if not isinstance(data, dict) or not data.get("name"):
        raise ValueError("share code is not a valid theme")
    return data


def export_theme(theme: Mapping[str, Any], path: str, home: Optional[Path] = None) -> Path:
    target = Path(path).expanduser()
    if target.parent and not target.parent.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        yaml.safe_dump(dict(theme), sort_keys=False, allow_unicode=True, width=1000),
        encoding="utf-8",
    )
    return target


def import_theme(source: str, home: Optional[Path] = None, *, apply: bool = True) -> dict[str, Any]:
    text = (source or "").strip()
    if not text:
        raise ValueError("empty theme source")
    if text.startswith(SHARE_PREFIX):
        theme = parse_share_code(text)
    else:
        path = Path(text).expanduser()
        if not path.is_file():
            # Maybe it's a bare name.
            theme = load_theme(text, home)
        else:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or not data.get("name"):
                raise ValueError(f"{path} is not a valid Hermes theme")
            theme = data
    written = write_theme(theme, home)
    if apply:
        apply_theme(str(theme["name"]), home)
    return {**dict(theme), "path": str(written)}


# ---------------------------------------------------------------------------
# Command surface
# ---------------------------------------------------------------------------

_USAGE = """usage: /theme [list]
       /theme <prompt>            generate + apply a theme
       /theme apply <name>        apply an installed theme
       /theme export <name> [file]
       /theme import <file|share>
       /theme delete <name>

Examples:
  /theme sunset gradient
  /theme deep ocean night
  /theme list
  /theme export sunset-glow ~/sunset.yaml"""


def _swatches(theme: Mapping[str, Any]) -> list[str]:
    palettes = theme.get("palettes") or {}
    out = []
    for label in ("dark", "light"):
        palette = palettes.get(label) or {}
        bg = (palette.get("background") or {}).get("hex", "??????")
        fg = (palette.get("midground") or {}).get("hex", "??????")
        accent = palette.get("warmGlow", "??????")
        out.append(f"{label}: {bg} · {fg} · accent {accent}")
    return out


def _card(theme: Mapping[str, Any], path: Optional[str] = None) -> str:
    lines = [
        f"✨ theme: {theme.get('label') or theme.get('name')}",
        f"   name: {theme.get('name')}",
        f"   mode: {theme.get('mode', 'auto')}",
        f"   source: {theme.get('source', 'prompt')}",
        f"   description: {theme.get('description', '')}",
    ]
    lines.extend(f"   {line}" for line in _swatches(theme))
    if path:
        lines.append(f"   saved: {path}")
    lines.append("   applied: dashboard.theme")
    return "\n".join(lines)


def _generate_and_apply(prompt: str, options: Mapping[str, Any], home: Optional[Path]) -> str:
    kwargs: dict[str, Any] = {"mode": str(options.get("mode") or "auto")}
    if options.get("image"):
        kwargs["image"] = str(options["image"])
    if options.get("seed") is not None:
        kwargs["seed"] = int(options["seed"])
    if options.get("name"):
        kwargs["name"] = str(options["name"])
    theme = generate_theme(prompt, **kwargs)
    path = write_theme(theme, home)
    apply_theme(str(theme["name"]), home)
    return _card(theme, str(path))


def _parse_options(args: list[str]) -> tuple[list[str], dict[str, Any]]:
    positional: list[str] = []
    options: dict[str, Any] = {}
    index = 0
    while index < len(args):
        arg = args[index]
        if arg in {"--mode", "-m"} and index + 1 < len(args):
            options["mode"] = args[index + 1]
            index += 2
            continue
        if arg in {"--image", "-i"} and index + 1 < len(args):
            options["image"] = args[index + 1]
            index += 2
            continue
        if arg in {"--seed", "-s"} and index + 1 < len(args):
            try:
                options["seed"] = int(args[index + 1])
            except ValueError:
                positional.append(arg)
                index += 1
                continue
            index += 2
            continue
        if arg in {"--name", "-n"} and index + 1 < len(args):
            options["name"] = args[index + 1]
            index += 2
            continue
        positional.append(arg)
        index += 1
    return positional, options


def theme_command(args: str = "", *, home: Optional[Path] = None) -> str:
    """Execute ``/theme`` arguments and return a human-readable reply."""
    raw = (args or "").strip()
    if not raw or raw in {"help", "?"}:
        return _USAGE
    tokens = raw.split()
    head = tokens[0].lower()

    if head in {"list", "ls"}:
        themes = list_themes(home)
        if not themes:
            return f"No themes yet in {themes_dir(home)}. Try: /theme sunset gradient"
        lines = [f"Themes in {themes_dir(home)}:"]
        for theme in themes:
            lines.append(f"  {theme.get('name'):<28} {theme.get('label', '')}")
        return "\n".join(lines)

    if head in {"apply", "use"}:
        target = " ".join(tokens[1:]) or ""
        if not target:
            return "usage: /theme apply <name>"
        try:
            apply_theme(target, home)
        except Exception as exc:
            return f"could not apply {target!r}: {exc}"
        return f"✓ applied theme {target!r} to dashboard.theme"

    if head in {"export"}:
        if len(tokens) < 2:
            return "usage: /theme export <name> [file]"
        name = tokens[1]
        target = " ".join(tokens[2:]) if len(tokens) > 2 else ""
        try:
            theme = load_theme(name, home)
        except Exception as exc:
            return f"could not load {name!r}: {exc}"
        destination = target or str((home or get_hermes_home()) / "exported" / f"{name}.yaml")
        try:
            path = export_theme(theme, destination, home)
        except Exception as exc:
            return f"could not export: {exc}"
        return f"✓ exported {name} to {path}\n  share: {share_code(theme)}"

    if head in {"import"}:
        source = " ".join(tokens[1:]) or ""
        if not source:
            return "usage: /theme import <file|share code>"
        try:
            result = import_theme(source, home, apply=True)
        except Exception as exc:
            return f"could not import: {exc}"
        return _card(result, str(result.get("path", "")))

    if head in {"delete", "rm", "remove"}:
        target = " ".join(tokens[1:]) or ""
        if not target:
            return "usage: /theme delete <name>"
        return "✓ deleted" if delete_theme(target, home) else f"no theme named {target!r}"

    if head in {"generate", "new"}:
        positional, options = _parse_options(tokens[1:])
        prompt = " ".join(positional)
        if not prompt:
            return "usage: /theme generate <prompt> [--mode light|dark|auto] [--image <path>]"
        try:
            return _generate_and_apply(prompt, options, home)
        except Exception as exc:
            return f"could not generate theme: {exc}"

    positional, options = _parse_options(tokens)
    prompt = " ".join(positional)
    if not prompt:
        return _USAGE
    try:
        return _generate_and_apply(prompt, options, home)
    except Exception as exc:
        return f"could not generate theme: {exc}"