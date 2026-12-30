/**
 * PREVIEW VIEW — which part of a page the user is looking at, for the page read.
 *
 * A script in the guest answers with the longest stretch of text on screen and
 * with what the user selected. `placeView` then finds that
 * stretch in the page text the reader already has, so what is reported is a
 * range of that text and never a second copy with rules of its own: whatever
 * the page text leaves out is left out here too.
 *
 * A stretch, not "first to last text on screen": a sticky header sits at the
 * start of the page and stays on screen, and would stretch the range over
 * everything scrolled past.
 */

import { secretKit, type SecretKit } from '@/lib/preview-secret'

import { type PreviewDriveGuest, runPreviewGuestScript, withPreviewDeadline } from './preview-drive-channels'

/** What the guest answers. */
export interface PreviewView {
  /** Characters of page text before `shown`, spaces not counted. */
  before: number
  /** What the user selected, unless it holds something protected. */
  selected?: string
  /** The text on screen, as the page's own text nodes hold it. */
  shown: string
}

export interface PlacedView {
  selected_text?: string
  /** 0-indexed offsets into the page text, as `start` and `end` are. */
  visible_end?: number
  visible_start?: number
  /** The text in that range, when it is short and not the whole page. */
  visible_text?: string
}

/** A screenful of prose is about 2,000 characters; past that the offsets say
 *  where to read without paying for the text twice. */
const VISIBLE_TEXT_MAX = 2_000

/** Cut between words, so a value that is masked further on is never cut in two. */
const clip = (text: string) =>
  text.length > VISIBLE_TEXT_MAX ? text.slice(0, VISIBLE_TEXT_MAX).replace(/\S*$/, '') + '…' : text

/** How much of each end of the stretch is compared to find it in the text. */
const ANCHOR = 300

// Both functions below are self-contained: stringified into the guest page, one
// by one, so neither may name anything outside itself.

/** What the user has selected, or '' when it holds anything protected. */
export function selectedInPage(doc: Document, secrets: SecretKit): string {
  const win = doc.defaultView
  const field = doc.activeElement as HTMLInputElement | null

  // A field's selection is not the document's, but Chromium answers the
  // document's with it, so the field is asked first and has the last word.
  if (field && (field.tagName === 'INPUT' || field.tagName === 'TEXTAREA')) {
    const from = field.selectionStart
    const to = field.selectionEnd

    if (typeof from === 'number' && typeof to === 'number' && to > from) {
      return secrets.isSecretControl(field) ? '' : field.value.slice(from, to)
    }
  }

  const selection = win ? win.getSelection() : null

  if (!selection || selection.isCollapsed || !selection.rangeCount) {
    return ''
  }

  const range = selection.getRangeAt(0)
  const shared = range.commonAncestorContainer
  const around = shared.nodeType === 1 ? (shared as Element) : shared.parentElement
  const text = selection.toString()

  if (!around) {
    return ''
  }

  // An element the page fills with what a password field holds.
  const held = secrets.ties(doc)(around, true)
  const said = text.trim().toLowerCase()

  if (secrets.repeats(held, text, true) || held.some(value => value.indexOf(said) !== -1)) {
    return ''
  }

  for (let up: Element | null = around; up; up = up.parentElement) {
    if (secrets.isSecretControl(up)) {
      return ''
    }
  }

  // The text of a selection never includes what an input in it holds.
  const marked = Array.from(around.querySelectorAll('textarea, [data-secret], [autocomplete]:not(input):not(select)'))

  return marked.some(node => range.intersectsNode(node) && secrets.isSecretControl(node)) ? '' : text
}

/** The longest stretch of text on screen, and how far into the page it is. */
export function shownInPage(doc: Document): Omit<PreviewView, 'selected'> {
  const maxNodes = 30_000
  const win = doc.defaultView

  if (!doc.body || !win || !win.innerHeight || !win.innerWidth) {
    return { before: 0, shown: '' }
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

    const up = el === doc.body || el === doc.documentElement ? null : el.parentElement
    let frame: Box | null = { bottom: win.innerHeight, left: 0, right: win.innerWidth, top: 0 }
    const style = win.getComputedStyle(el)

    if (up && style.position !== 'fixed') {
      frame = frameOf(up)
    }

    if (style.display === 'none' || /^(SCRIPT|STYLE|NOSCRIPT|TEMPLATE|TEXTAREA|SELECT)$/.test(el.tagName)) {
      frame = null
    }

    if (frame && up && (style.overflowX !== 'visible' || style.overflowY !== 'visible')) {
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
  const walker = doc.createTreeWalker(doc.body, 4)
  let passed = 0
  let run = { before: 0, shown: '' }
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

    const over = doc.elementFromPoint ? doc.elementFromPoint((left + right) / 2, (top + bottom) / 2) : null

    if (over && !over.contains(parent) && !parent.contains(over)) {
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
    if (part.from > 0 || !run.shown) {
      run = { before: passed + bare(text.slice(0, part.from)), shown: '' }
    }

    run.shown += text.slice(part.from, part.to) + ' '

    if (run.shown.length > best.shown.length) {
      best = run
    }
  }

  for (let n = 0, node = walker.nextNode(); node && n < maxNodes; n++, node = walker.nextNode()) {
    const text = node.nodeValue || ''
    const parent = node.parentElement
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
      run = { before: 0, shown: '' }
    }

    passed += bare(text)
  }

  return best
}

/** The expression a guest page answers with a `PreviewView`. */
export const previewViewScript = () => `(function () {
  var view = (${shownInPage.toString()})(document);
  view.selected = (${selectedInPage.toString()})(document, (${secretKit.toString()})());
  return view;
})()`

/** Ask a guest page. A page that cannot answer costs the read these fields and
 *  nothing else. */
export async function readPreviewView(guest: PreviewDriveGuest, lifetime?: AbortSignal): Promise<null | PreviewView> {
  try {
    return (await withPreviewDeadline(
      signal => runPreviewGuestScript(guest, previewViewScript(), signal),
      lifetime
    )) as null | PreviewView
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

/** The occurrence of `needle` closest to `near`; -1 when there is none. */
function closest(text: string, needle: string, near: number): number {
  const after = text.indexOf(needle, near)
  const before = text.lastIndexOf(needle, near)

  return before < 0 || (after >= 0 && after - near <= near - before) ? after : before
}

/** The guest's answer as fields of a page read, in terms of `text`. */
export function placeView(text: string, view: null | PreviewView | undefined): PlacedView {
  const placed: PlacedView = view?.selected?.trim() ? { selected_text: clip(view.selected.trim()) } : {}
  const shown = squeeze(view?.shown ?? '').text

  if (!view || !shown) {
    return placed
  }

  const page = squeeze(text)
  const head = closest(page.text, shown.slice(0, ANCHOR), view.before)
  const tail = shown.slice(-ANCHOR)
  const last = closest(page.text, tail, head + shown.length - tail.length)

  if (head < 0 || last < 0 || last + tail.length <= head) {
    return placed
  }

  const from = page.at[head]
  const to = page.at[last + tail.length - 1] + 1

  return {
    ...placed,
    visible_end: to,
    visible_start: from,
    ...(to - from <= VISIBLE_TEXT_MAX && to - from < text.trim().length ? { visible_text: text.slice(from, to) } : {})
  }
}
