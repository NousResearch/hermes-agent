# Docs share cards

`card.html` is the source of the docs share card: the navy Nous "Retro" field, the pixel HERMES-AGENT wordmark, the
engraved wing and the tone ramp, with a deterministic `render(t)` for the looping video. It produces three committed
files:

| File | What |
|---|---|
| `public/img/og/docs.png` | the site-wide card (`SITE_CARD` in `src/lib/og-card.ts`) |
| `public/img/og/docs.mp4` | the 5 s loop every page shares as `og:video`; after re-rendering it, bump `v` in `SITE_VIDEO` (`src/lib/og-card.ts`) so Discord fetches the new file instead of its cached copy |
| `og/assets/page-bg.png` | the per-page background; `src/app/og/[...slug]/route.tsx` sets the title, section and description over it with `next/og` |

Re-render after changing `card.html` (needs Python 3, playwright-core, a Chromium and ffmpeg):

```sh
OUT=$(mktemp -d)
python3 build.py "$OUT"
CHROMIUM=/path/to/chrome node render.mjs "$OUT"
for n in docs page-bg; do ffmpeg -y -i "$OUT/$n@2x.png" -vf scale=1200:630:flags=lanczos "$OUT/$n.png"; done
ffmpeg -y -framerate 24 -i "$OUT/frames/f%04d.png" -vf scale=1200:630:flags=lanczos \
  -c:v libx264 -pix_fmt yuv420p -crf 22 -movflags +faststart -an "$OUT/docs.mp4"
cp "$OUT/docs.png" "$OUT/docs.mp4" ../../public/img/og/ && cp "$OUT/page-bg.png" ../assets/
```

Fonts: Oswald, Mona Sans and DM Mono (SIL Open Font License), fetched from Google Fonts for the render; the static
TTFs in `../assets/fonts/` are the ones the build uses.
