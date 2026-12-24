// Rasterise an SVG string to PNG and copy it to the clipboard. Self-contained
// SVGs only (inline styles): Pele output with its palette written onto the
// root qualifies. Falls back to copying the SVG markup as text where image
// clipboard writes aren't permitted.

import { writeClipboardText } from '@/lib/clipboard'

// A percentage width or height is not an intrinsic size (parseFloat("100%")
// would make a 100px PNG); fall back to the viewBox for those.
function isPercentLength(raw: string | null): boolean {
  return Boolean(raw?.trim().endsWith('%'))
}

function viewBoxSize(el: Element): { height: number; width: number } | null {
  const [, , vbW, vbH] = (el.getAttribute('viewBox') || '').split(/[\s,]+/).map(Number)

  return vbW > 0 && vbH > 0 ? { height: vbH, width: vbW } : null
}

function parseSvgLength(raw: string | null): number | null {
  if (!raw || isPercentLength(raw)) {
    return null
  }

  const value = Number.parseFloat(raw)

  return Number.isFinite(value) ? value : null
}

export function svgSize(svg: string): { height: number; width: number } {
  const el = new DOMParser().parseFromString(svg, 'image/svg+xml').documentElement
  const width = parseSvgLength(el.getAttribute('width'))
  const height = parseSvgLength(el.getAttribute('height'))

  if (width && height) {
    return { height, width }
  }

  return viewBoxSize(el) ?? { height: 600, width: 800 }
}

const parseModelSvg = (svg: string) => new DOMParser().parseFromString(svg, 'text/html').querySelector('svg')

/** Screen-reader text for a model-authored SVG: its own title and description, else the text it draws. */
export function svgAltText(svg: string): string {
  const el = parseModelSvg(svg)

  const read = (selector: string, separator: string) =>
    Array.from(el?.querySelectorAll(selector) ?? [], node => node.textContent?.trim())
      .filter(Boolean)
      .join(separator)

  return read(':scope > title, :scope > desc', ' — ') || read('text', ' ')
}

// Model-authored SVG renders as an <img>, never as inline DOM. Blink loads an
// SVG image in secure mode: no scripts, no outside fetches, and its <style>
// rules and ids stay inside the image. Inline markup shared the app's
// document, so one SVG's `body{…}` repainted the whole window and a second
// `id="g"` gradient painted the first one's colours; the sanitizer that made
// inline safe also dropped <use> and SMIL animation.
//
// An image inherits nothing from the page either, so the caller passes the text
// colour and font inline markup would have had; without them `currentColor` is
// black (invisible on a dark theme) and unstyled text is Times.
export function svgImageSrc(svg: string, inherited?: { color: string; fontFamily: string }): null | string {
  // HTML-parse + XML-serialise: adds the xmlns a model often omits (an image
  // without it renders nothing) and repairs HTML-only syntax.
  const el = parseModelSvg(svg)

  if (!el) {
    return null
  }

  // The HTML parser keeps a <foreignObject> label's `xmlns` as a plain
  // attribute; next to the one the serializer declares it would be a duplicate.
  for (const node of el.querySelectorAll('[xmlns]')) {
    node.removeAttribute('xmlns')
  }

  // XML rejects `--` inside a comment, so a `<!-- ---- chart ---- -->` divider
  // would break the whole image.
  const comments = el.ownerDocument.createNodeIterator(el, NodeFilter.SHOW_COMMENT)

  for (let node = comments.nextNode(); node; node = comments.nextNode()) {
    ;(node as Comment).remove()
  }

  // No pixel size at all: an image would fall back to 300×150. Use the viewBox
  // so it keeps the size the author drew it at.
  const box = viewBoxSize(el)

  if (box && !parseSvgLength(el.getAttribute('width')) && !parseSvgLength(el.getAttribute('height'))) {
    el.setAttribute('width', String(box.width))
    el.setAttribute('height', String(box.height))
  }

  // Presentation attributes rank below every author style rule.
  for (const [name, value] of [
    ['color', inherited?.color],
    ['font-family', inherited?.fontFamily]
  ] as const) {
    if (value && !el.hasAttribute(name)) {
      el.setAttribute(name, value)
    }
  }

  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(new XMLSerializer().serializeToString(el))}`
}

export function svgToPngBlob(svg: string, scale = 2): Promise<Blob> {
  const { height, width } = svgSize(svg)

  return new Promise((resolve, reject) => {
    const image = new Image()

    image.onload = () => {
      const canvas = document.createElement('canvas')
      canvas.width = Math.max(1, Math.round(width * scale))
      canvas.height = Math.max(1, Math.round(height * scale))

      const ctx = canvas.getContext('2d')

      if (!ctx) {
        reject(new Error('no 2d context'))

        return
      }

      ctx.scale(scale, scale)
      ctx.drawImage(image, 0, 0, width, height)
      canvas.toBlob(blob => (blob ? resolve(blob) : reject(new Error('toBlob failed'))), 'image/png')
    }

    image.onerror = () => reject(new Error('svg load failed'))
    image.src = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`
  })
}

export async function copySvgAsPng(svg: string): Promise<void> {
  // An insecure origin has no image clipboard: copy the markup while the click still counts.
  if (!navigator.clipboard?.write || typeof ClipboardItem === 'undefined') {
    return writeClipboardText(svg)
  }

  try {
    const blob = await svgToPngBlob(svg)

    await navigator.clipboard.write([new ClipboardItem({ 'image/png': blob })])
  } catch {
    await writeClipboardText(svg)
  }
}
