# Fonts & wordmarks

Embedding a *designed* typeface (not `system-ui`/Segoe) for a video title,
seed-image wordmark, or logo lockup.

## Pull a woff2 (Google Fonts)

Google Fonts only serves woff2 to a modern UA. Fetch the CSS2 endpoint, then
grab the **latin** subset:

```bash
UA="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
curl -s -A "$UA" "https://fonts.googleapis.com/css2?family=Bodoni+Moda:ital,wght@0,700;1,400&display=swap"
```

The response holds several `@font-face` blocks — one per unicode-range (latin,
latin-ext, vietnamese…) and per style. Download the block whose `unicode-range`
lists `U+0000-00FF`; a naive first-match can land you on a non-latin subset or
the last block. One woff2 per weight/style you actually use. A valid woff2
starts with `wOF2`; a ~1–2 KB file is usually a 404 page, not a font.

## Embed & load

```css
@font-face{font-family:'X';src:url(data:font/woff2;base64,…) format('woff2');font-weight:700;font-style:normal;font-display:swap}
```

Canvas: `ctx.font = '700 152px "X", serif'`. Warm up with
`document.fonts.load('700 150px "X"').catch(()=>{})` — fire-and-forget, never
gate the anim clock on it (headless can hang the promise). Keep the
`data:font/woff2;base64,` prefix in exactly one place; injecting raw base64
with no prefix breaks the asset silently.

## Show a comparison FIRST

Build ONE html with each candidate as its own base64 `@font-face` and a
stacked sample of `WORDMARK` + tagline per face; open it in the preview pane
(serve over localhost so nothing blocks) and have the user pick a number. Don't
render the full video until a face is chosen — taste is subjective and you will
guess wrong on the first try.

## Candidate starting set (by feel)

- Premium modern tech — Space Grotesk, Sora
- Editorial / high-contrast serif — Bodoni Moda, Playfair Display
- Classical Roman (mythic / monumental) — Cinzel
- Poster / condensed — Bebas Neue, Oswald
- Heavy display grotesque — Archivo Black
- Artsy / distinctive — Syne, Unbounded
- Sci-fi (use sparingly, reads gimmicky) — Michroma, Orbitron
