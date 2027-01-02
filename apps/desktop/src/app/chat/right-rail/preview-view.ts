/**
 * PREVIEW VIEW — which part of a page the user is looking at, for the page read.
 *
 * Scripts in the guest say what is on screen and what is selected. That is only
 * ever a search term: `placeView` looks it up in the page text the same read
 * returns and answers with a slice of that text. So nothing can be told here
 * that the read does not tell already, and what may be told is decided in one
 * place, by whoever makes the page text.
 *
 * On screen is one stretch, not "first to last text on screen": a sticky header
 * sits at the start of the page and stays on screen, and would stretch the range
 * over everything scrolled past.
 */

import { type SecretKit, secretKit } from '@/lib/preview-secret'

import { type PreviewDriveGuest, runPreviewGuestScript, withPreviewDeadline } from './preview-drive-channels'
import { previewDocumentOf } from './preview-script-runner'

/** What the guest answers. */
export interface PreviewView {
  /** The selected page text and a little of what is around it. The same few
   *  letters can stand elsewhere on the page; their surroundings do not. */
  selected: null | { after: string; before: string; text: string }
  /** The text on screen, one piece per text node, and how many characters of
   *  the page come before it, spaces not counted. */
  shown: Shown
  /** The same for what components draw, which the page text tells after the
   *  page's own. Null without components. */
  shownInside?: null | Shown
}

interface Shown {
  before: number
  pieces: string[]
  size: number
}

export interface PlacedView {
  selected_text?: string
  /** 0-indexed offsets into the page text, as `start` and `end` are. */
  visible_end?: number
  visible_start?: number
  /** The text in that range, when it is short and inside what was returned. */
  visible_text?: string
}

/** A screenful of prose is about 2,000 characters; past that the offsets say
 *  where to read without paying for the text twice. */
const VISIBLE_TEXT_MAX = 2_000

/** How much of each end of the stretch is compared to find it in the text. */
const ANCHOR = 200

// Both functions below are self-contained: stringified into the guest page, one
// by one, so neither may name anything outside itself. Helpers come by argument.

/** The selected page text. What is selected inside a form field is not text of
 *  the page: it is in no text node that is laid out. */
export function selectedInPage(doc: Document, inside: ShadowRoot[]): PreviewView['selected'] {
  const context = 20
  const maxNodes = 30_000

  /** The selection inside `root` itself: a component keeps its own. */
  const rangeIn = (root: Document | ShadowRoot): null | Range => {
    const holder = root as { getSelection?: () => null | Selection }
    const selection = holder.getSelection ? holder.getSelection() : null

    if (!selection || !selection.rangeCount || selection.isCollapsed) {
      return null
    }

    const range = selection.getRangeAt(0)

    return range.commonAncestorContainer.getRootNode() === root ? range : null
  }

  const root = doc.body && [doc, ...inside].find(rangeIn)
  const range = root && rangeIn(root)

  if (!root || !range) {
    return null
  }

  const probe = doc.createRange()
  const walker = doc.createTreeWalker(root === doc ? doc.body : root, 4)
  const found = { after: '', before: '', text: '' }

  const laidOut = (node: Node): boolean => {
    probe.selectNodeContents(node)
    const box = probe.getBoundingClientRect()

    return box.width > 0 || box.height > 0
  }

  for (
    let n = 0, node = walker.nextNode();
    node && n < maxNodes && found.after.length < context;
    n++, node = walker.nextNode()
  ) {
    const text = node.nodeValue || ''

    if (!text.trim() || !laidOut(node)) {
      continue
    }

    const inside = range.intersectsNode(node)
    const past = !inside && range.comparePoint(node, 0) > 0
    const from = node === range.startContainer ? range.startOffset : inside ? 0 : past ? 0 : text.length
    const to = node === range.endContainer ? range.endOffset : inside ? text.length : from

    found.before = (found.before + text.slice(0, from).replace(/\s+/g, '')).slice(-context)
    found.text += text.slice(from, to)
    found.after += text.slice(to).replace(/\s+/g, '')
  }

  found.after = found.after.slice(0, context)

  return found.text.trim() ? found : null
}

/** The longest stretch of text on screen, and how far into the page it is: of
 *  the page's own text, or of what the components `inside` it draw. */
export function shownInPage(doc: Document, secrets: SecretKit, inside: ShadowRoot[]): Shown {
  const maxNodes = 30_000
  const win = doc.defaultView

  if (!doc.body || !win || !win.innerHeight || !win.innerWidth) {
    return { before: 0, pieces: [], size: 0 }
  }

  interface Box {
    bottom: number
    left: number
    right: number
    top: number
  }

  // Per element: the part of the window its text can show in, or null when its
  // text is not on the page at all (hidden, or kept for screen readers).
  const frames = new Map<Element, Box | null>()

  const frameOf = (el: Element): Box | null => {
    const known = frames.get(el)

    if (known !== undefined) {
      return known
    }

    const up = el === doc.body || el === doc.documentElement ? null : secrets.above(el)
    let frame: Box | null = { bottom: win.innerHeight, left: 0, right: win.innerWidth, top: 0 }
    const style = win.getComputedStyle(el)
    // Without a box, as a slot is, it neither clips nor stays put.
    const open = style.display === 'contents'

    if (up && (open || style.position !== 'fixed')) {
      frame = frameOf(up)
    }

    if (style.display === 'none' || /^(SCRIPT|STYLE|NOSCRIPT|TEMPLATE|TEXTAREA|SELECT)$/.test(el.tagName)) {
      frame = null
    }

    if (frame && up && !open && (style.overflowX !== 'visible' || style.overflowY !== 'visible')) {
      const box = el.getBoundingClientRect()

      frame =
        box.width < 3 || box.height < 3
          ? null
          : {
              bottom: Math.min(frame.bottom, box.bottom),
              left: Math.max(frame.left, box.left),
              right: Math.min(frame.right, box.right),
              top: Math.max(frame.top, box.top)
            }
    }

    frames.set(el, frame)

    return frame
  }

  /** `outer.contains(el)` that also follows slots and components. */
  const holds = (outer: Element, el: Element): boolean => {
    for (let at: Element | null = el; at; at = secrets.above(at)) {
      if (at === outer) {
        return true
      }
    }

    return false
  }

  /** What is drawn on top at a point, inside components too. */
  const topAt = (x: number, y: number): Element | null => {
    let hit = doc.elementFromPoint ? doc.elementFromPoint(x, y) : null

    for (let root = hit && hit.shadowRoot; hit && root && root.nodeType === 11; root = hit.shadowRoot) {
      const inner = root.elementFromPoint(x, y)

      if (!inner || inner.getRootNode() !== root) {
        break
      }

      hit = inner
    }

    return hit
  }

  const range = doc.createRange()

  const boxOf = (node: Node, from: number, to: number) => {
    range.setStart(node, from)
    range.setEnd(node, to)

    return range.getBoundingClientRect()
  }

  /** The smallest offset for which `test` holds; it holds from there on. */
  const first = (length: number, test: (at: number) => boolean): number => {
    let low = 0
    let high = length

    while (low < high) {
      const mid = (low + high) >> 1

      if (test(mid)) {
        high = mid
      } else {
        low = mid + 1
      }
    }

    return low
  }

  const bare = (text: string) => text.replace(/\s+/g, '').length
  let passed = 0
  let run: Shown = { before: 0, pieces: [], size: 0 }
  let best = run

  /** The characters of `node` on screen, as offsets; null when there are none. */
  const partShown = (node: Node, parent: Element, box: Box, frame: Box): null | { from: number; to: number } => {
    const length = (node.nodeValue || '').length
    const left = Math.max(box.left, frame.left)
    const right = Math.min(box.right, frame.right)
    const top = Math.max(box.top, frame.top)
    const bottom = Math.min(box.bottom, frame.bottom)

    // A sliver of a line at the edge is not something anyone is reading.
    if (right - left <= 2 || bottom - top <= 4) {
      return null
    }

    const over = topAt((left + right) / 2, (top + bottom) / 2)

    if (over && !holds(over, parent) && !holds(parent, over)) {
      return null
    }

    // One node can be a whole article: keep the lines that show. Growing a
    // range from either end only ever moves its edge one way.
    return {
      from: box.top < frame.top - 4 ? Math.max(0, first(length, i => boxOf(node, 0, i).bottom > frame.top + 4) - 1) : 0,
      to: box.bottom > frame.bottom + 4 ? first(length, i => boxOf(node, i, length).top >= frame.bottom - 4) : length
    }
  }

  const add = (text: string, part: { from: number; to: number }) => {
    // Cut at the top: whatever ran before it is off screen.
    if (part.from > 0 || !run.size) {
      run = { before: passed + bare(text.slice(0, part.from)), pieces: [], size: 0 }
    }

    run.pieces.push(text.slice(part.from, part.to))
    run.size += part.to - part.from

    if (run.size > best.size) {
      best = run
    }
  }

  let n = 0

  for (const root of [doc.body, ...inside]) {
    const walker = doc.createTreeWalker(root, 4)

    if (root === inside[0]) {
      best = run = { before: 0, pieces: [], size: 0 }
    }

    for (let node = walker.nextNode(); node && n < maxNodes; n++, node = walker.nextNode()) {
      const text = node.nodeValue || ''
      const parent = secrets.above(node)
      const frame = parent && text.trim() ? frameOf(parent) : null

      if (!parent || !frame || win.getComputedStyle(parent).visibility !== 'visible') {
        continue
      }

      const box = boxOf(node, 0, text.length)

      // Not laid out, so not in the page's text either.
      if (!box.width && !box.height) {
        continue
      }

      const part = partShown(node, parent, box, frame)

      if (part) {
        add(text, part)
      }

      if (!part || part.to < text.length) {
        run = { before: 0, pieces: [], size: 0 }
      }

      passed += bare(text)
    }
  }

  return best
}

/** The expression a guest page answers with a `PreviewView`. */
export const previewViewScript = () => `(function () {
  var secrets = (${secretKit.toString()})();
  var shown = ${shownInPage.toString()};
  var inside = secrets.shadows(document);
  return {
    selected: (${selectedInPage.toString()})(document, inside),
    shown: shown(document, secrets, []),
    shownInside: inside.length ? shown(document, secrets, inside) : null
  };
})()`

/** A read that takes longer than this is answered without a view: the bridge to
 *  a popped-out browser gives up on the whole read soon after. */
const READ_BUDGET_MS = 7_000
const VIEW_MS = 1_000

/** Ask a guest page, for a read that began at `started` and has its text. A page
 *  that cannot answer in time, or is another page by then, costs the read these
 *  fields and nothing else. */
export async function readPreviewView(
  guest: PreviewDriveGuest,
  tabId: string,
  started: number,
  lifetime?: AbortSignal
): Promise<null | PreviewView> {
  const documentNow = () => previewDocumentOf(tabId)?.generation
  const from = documentNow()
  const left = Math.min(VIEW_MS, started + READ_BUDGET_MS - Date.now())

  if (left <= 0) {
    return null
  }

  try {
    const view = await withPreviewDeadline(
      signal => runPreviewGuestScript(guest, previewViewScript(), signal),
      lifetime,
      left
    )

    return documentNow() === from ? (view as null | PreviewView) : null
  } catch {
    return null
  }
}

/** Lower case without spaces, and where each character came from. The page text
 *  is laid out (line breaks, capitals from CSS); a text node is not. */
function squeeze(text: string): { at: number[]; text: string } {
  const at: number[] = []
  let out = ''

  for (let i = 0; i < text.length; i++) {
    const character = text[i]

    if (character.trim()) {
      const lower = character.toLowerCase()

      out += lower.length === 1 ? lower : character
      at.push(i)
    }
  }

  return { at, text: out }
}

type Squeezed = ReturnType<typeof squeeze>

/** The occurrence of `needle` closest to `near`; -1 when there is none. */
function closest(text: string, needle: string, near: number): number {
  const after = text.indexOf(needle, near)
  const before = text.lastIndexOf(needle, near)

  return before < 0 || (after >= 0 && after - near <= near - before) ? after : before
}

/** Where the text on screen is in the page text. A piece the page text leaves
 *  out is skipped at either end, and does not hide the pieces next to it. */
function rangeOf(page: Squeezed, { before, pieces }: Shown): null | { from: number; to: number } {
  const said = pieces.map(piece => squeeze(piece).text).filter(Boolean)
  const shown = said.join('')

  let skipped = 0
  let head = -1

  for (const piece of said) {
    const near = before + skipped

    head = closest(page.text, shown.slice(skipped, skipped + ANCHOR), near)
    head = head < 0 ? closest(page.text, piece, near) : head

    if (head >= 0) {
      break
    }

    skipped += piece.length
  }

  let end = shown.length

  for (const piece of head < 0 ? [] : said.reverse()) {
    const near = head + end - skipped

    for (const anchor of [shown.slice(Math.max(skipped, end - ANCHOR), end), piece]) {
      const last = closest(page.text, anchor, near - anchor.length)

      if (last >= head) {
        return { from: page.at[head], to: page.at[last + anchor.length - 1] + 1 }
      }
    }

    end -= piece.length
  }

  return null
}

/** Where the selection is in the page text, from `start` on. What stands before
 *  or after it has to be there too: next to something the page text leaves out,
 *  only one of the two can be. */
function selectionIn(page: Squeezed, start: number, selected: NonNullable<PreviewView['selected']>) {
  const [before, text, after] = [selected.before, selected.text, selected.after].map(part => squeeze(part).text)
  const first = Math.max(
    0,
    page.at.findIndex(at => at >= start)
  )
  const led = page.text.indexOf(before + text, Math.max(0, first - before.length))
  let at = -1

  if (before ? led >= 0 : page.text.startsWith(text)) {
    at = before ? led + before.length : 0
  } else if (after) {
    at = page.text.indexOf(text + after, first)
  } else if (page.text.endsWith(text)) {
    at = page.text.length - text.length
  }

  return at < 0 || !text ? null : { from: page.at[at], to: page.at[at + text.length - 1] + 1 }
}

/** The guest's answer as fields of a read that returned `start` to `end` of the
 *  page `text`. Both texts here are slices of what was returned. */
export function placeView(text: string, start: number, end: number, view?: null | PreviewView): PlacedView {
  const placed: PlacedView = {}

  if (!view) {
    return placed
  }

  const page = squeeze(text)
  // The longer one, unless the page text leaves it out.
  const stretches = [view.shown, view.shownInside].filter(one => !!one).sort((a, b) => b.size - a.size)
  const visible = stretches.reduce<ReturnType<typeof rangeOf>>((found, one) => found || rangeOf(page, one), null)

  if (visible) {
    const { from, to } = visible
    const returned = from >= start && to <= end

    placed.visible_start = from
    placed.visible_end = to

    if (returned && to - from <= VISIBLE_TEXT_MAX && to - from < text.slice(start, end).trim().length) {
      placed.visible_text = text.slice(from, to)
    }
  }

  const selected = view.selected && selectionIn(page, start, view.selected)

  if (selected && selected.from >= start && selected.to <= end) {
    const slice = text.slice(selected.from, selected.to)

    placed.selected_text = slice.length > VISIBLE_TEXT_MAX ? slice.slice(0, VISIBLE_TEXT_MAX) + '…' : slice
  }

  return placed
}
