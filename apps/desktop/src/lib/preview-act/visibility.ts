/**
 * VISIBILITY — is this element actually there, and is it on screen.
 *
 * Two different questions with two different answers. `visible` decides whether
 * an element belongs in the inventory at all: painted, not screen-reader-only,
 * not buried under something else. `onScreen` decides whether the overlay
 * should draw a box around it, which is a narrower question — the inventory
 * includes things below the fold the agent will scroll to, and the overlay
 * does not.
 *
 * Most of what is here exists because of a specific class of thing that looks
 * interactive and is not: the sr-only recipe in both its spellings, a control
 * inside an `aria-hidden` subtree, a 1px box parked at the document origin, an
 * element under a cookie wall. Each one of those, admitted, is an action the
 * agent takes that visibly does nothing.
 *
 * SELF-CONTAINMENT: see `naming.ts`. Same contract, same reason for the
 * factory shape.
 */

import type { SecretKit } from '../preview-secret'

import type { SpotsKit, spotsKit } from './spots'

/** Where an element is on the page. One that is `display: contents` has no box
 *  of its own and stands where the first thing on show inside it does. */
interface Stand {
  /** Whose painting decides whether it can be seen. */
  by: Element
  el: Element
  rect: DOMRect
}

export interface VisibilityKit {
  /** Scroll the page so that `el` is in the middle of it. */
  bring(el: Element): void
  /** Drawn where a scroll can show it, however small or covered. Only a tick
   *  box, radio or file input may be see-through. */
  drawn(el: Element): boolean
  /** `outer.contains(node)` that also follows slots and shadow hosts. */
  holds(outer: Element, node: Element): boolean
  /** Still on the page: attached, and so is every frame around it, each still
   *  showing the document the element belongs to. */
  live(el: Element): boolean
  /** In the viewport right now, and not a page-sized wrapper. */
  onScreen(el: Element): boolean
  /** The frame `el`'s document is shown in, and a point of that document in the
   *  viewport the frame sits in; null in the top document. */
  outward(el: Element, x: number, y: number): null | { frame: Element; x: number; y: number }
  /** The element's box in its own document's viewport. */
  rectOf(el: Element): DOMRect
  /** The element's box in the TOP document's viewport, which is where real
   *  input is aimed. Its own rect stops at the edge of the frame it is in. */
  place(el: Element): { height: number; left: number; top: number; width: number }
  /** Painted at all, ancestors included. */
  shown(el: Element): boolean
  /** Painted, big enough to aim at, not buried: and there `now`, or once the
   *  page or a box in it is scrolled back. Empty when no scroll shows it. */
  reach(el: Element): '' | 'now' | 'scroll'
  /** Where a press reaches an element. */
  spots: SpotsKit
  /** `reach` in any way. Scrolling alone never changes the answer. */
  visible(el: Element): boolean
}

/** Build the visibility tests against one document and its view. */
export function visibilityKit(
  doc: Document,
  win: null | Window,
  secrets: SecretKit,
  makeSpots: typeof spotsKit
): VisibilityKit {
  // Frames already judged. A kit lives for one trip into the page, and an
  // embedded form asks about the same frame once per control.
  const frames = new Map<Element, '' | 'now' | 'scroll'>()
  const unusable = new Map<Element, boolean>()

  const viewOf = (el: Element) => (el.ownerDocument === doc ? win : el.ownerDocument.defaultView)

  const stand = (el: Element): null | Stand => {
    if (!secrets.boxless(el)) {
      return { by: el, el, rect: el.getBoundingClientRect() }
    }

    for (const node of Array.from(secrets.inside(el))) {
      const at = node.nodeType === 1 ? stand(node as Element) : node.nodeType === 3 ? written(el, node as Text) : null

      if (at && at.rect.width >= 3 && at.rect.height >= 3 && shown(at.by)) {
        return at
      }
    }

    return null
  }

  /** Where text is that sits directly in something without a box. */
  const written = (el: Element, text: Text): null | Stand => {
    if (!/\S/.test(text.nodeValue || '') || !secrets.inked(text)) {
      return null
    }

    const range = text.ownerDocument.createRange()
    range.selectNodeContents(text)

    return { by: boxed(el), el, rect: range.getBoundingClientRect() }
  }

  /** `el`, or the nearest element around it that has a box. */
  const boxed = (el: Element): Element => {
    let at = el

    for (let up = climb(at); up && secrets.boxless(at); up = climb(at)) {
      at = up
    }

    return at
  }

  /** The elements that have a box among `els` and, for one that has none, what
   *  is inside it. */
  const boxes = (els: Element[]): Element[] =>
    els.reduce<Element[]>((all, el) => all.concat(secrets.boxless(el) ? boxes(drawnIn(el)) : el), [])

  const drawnIn = (el: Element): Element[] =>
    Array.from(secrets.inside(el)).filter((node): node is Element => node.nodeType === 1)

  const rectOf = (el: Element): DOMRect => {
    const at = stand(el)

    return at ? at.rect : el.getBoundingClientRect()
  }

  const bring = (el: Element) => {
    const at = stand(el)

    if (!at || at.by === at.el) {
      const target = at ? at.el : el

      if (target.scrollIntoView) {
        target.scrollIntoView({ behavior: 'instant', block: 'center', inline: 'nearest' })
      }

      return
    }

    // Bare text has no element that scrolls just it into view.
    const off = (at: { left: number; top: number }, width: number, height: number) => {
      const { bottom, left, right, top } = rectOf(el)
      const aside = left < at.left || right > at.left + width

      return {
        behavior: 'instant',
        left: aside ? (left + right) / 2 - at.left - width / 2 : 0,
        top: (top + bottom) / 2 - at.top - height / 2
      } as const
    }

    for (const box of scrollers(el).boxes) {
      box.scrollBy(off(box.getBoundingClientRect(), box.clientWidth, box.clientHeight))
    }

    const view = viewOf(el)
    const frame = frameOf(el)

    if (view) {
      view.scrollBy(off({ left: 0, top: 0 }, view.innerWidth, view.innerHeight))
    }

    if (frame) {
      bring(frame)
    }
  }

  /** The frame `el`'s document is shown in, or null in the top document. */
  const frameOf = (el: Element): HTMLElement | null => {
    const view = el.ownerDocument === doc ? null : el.ownerDocument.defaultView

    return view ? (view.frameElement as HTMLElement | null) : null
  }

  const live = (el: Element): boolean => {
    for (let at = el; at.isConnected;) {
      if (at.ownerDocument === doc) {
        return true
      }

      const frame = frameOf(at) as HTMLIFrameElement | null

      if (!frame || frame.contentDocument !== at.ownerDocument) {
        return false
      }

      at = frame
    }

    return false
  }

  /** From a frame's own viewport to the one the frame sits in: past its border
   *  and padding, and through any scaling the page applies to it. */
  const lift = (frame: HTMLElement) => {
    const box = frame.getBoundingClientRect()
    const view = viewOf(frame)
    const style = view ? view.getComputedStyle(frame) : null
    const wide = frame.offsetWidth ? box.width / frame.offsetWidth : 1
    const tall = frame.offsetHeight ? box.height / frame.offsetHeight : 1
    const left = frame.clientLeft + ((style && parseFloat(style.paddingLeft)) || 0)
    const top = frame.clientTop + ((style && parseFloat(style.paddingTop)) || 0)

    return { left: box.left + left * wide, tall, top: box.top + top * tall, wide }
  }

  const outward = (el: Element, x: number, y: number) => {
    const frame = frameOf(el)
    const up = frame && lift(frame)

    return up ? { frame: frame!, x: up.left + x * up.wide, y: up.top + y * up.tall } : null
  }

  const place = (el: Element) => {
    const box = rectOf(el)
    const at = { height: box.height, left: box.left, top: box.top, width: box.width }

    for (let frame = frameOf(el); frame; frame = frameOf(frame)) {
      const up = lift(frame)

      at.height *= up.tall
      at.left = up.left + at.left * up.wide
      at.top = up.top + at.top * up.tall
      at.width *= up.wide
    }

    return at
  }

  /** On screen right now, and worth drawing a box around. The field is strictly
   *  viewport-bound: a mark past the fold is one nobody can see, it spends the
   *  budget that should have gone to what IS on screen, and the ones parked far
   *  off to the side were landing as stray labels in the corner. */
  const onScreen = (el: Element): boolean => {
    if (!win) {
      return false
    }

    // Inside a frame it has to be in view in the frame, and the frame in view.
    for (let at: Element | null = el; at; at = frameOf(at)) {
      const seen = rectOf(at)
      const view = viewOf(at) || win

      if (seen.right <= 0 || seen.bottom <= 0 || seen.left >= view.innerWidth || seen.top >= view.innerHeight) {
        return false
      }
    }

    const box = place(el)

    // Page-sized wrappers. Outlining one draws a rectangle around the whole
    // screen, which says nothing and frames everything inside it as if it
    // mattered. Full-width banners are fine — it takes both dimensions.
    return !(box.width >= win.innerWidth * 0.95 && box.height >= win.innerHeight * 0.9)
  }

  /** Painted at all, ancestors included. */
  const shown = (el: Element): boolean => {
    // Folds in display/visibility/opacity/content-visibility inherited from an
    // ANCESTOR, which this element's own computed style does not report: inside
    // a parent at opacity 0, every child still reads back opacity 1.
    const seen = (el as Element & { checkVisibility?: (opts: object) => boolean }).checkVisibility

    if (typeof seen === 'function' && !seen.call(el, { checkOpacity: true, checkVisibilityCSS: true })) {
      return false
    }

    const view = viewOf(el)
    const style = view && view.getComputedStyle ? view.getComputedStyle(el) : null

    if (style) {
      if (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') {
        return false
      }

      // The screen-reader-only recipe, both spellings: the deprecated `clip` and
      // the modern `clip-path: inset(50%)`. Neither exists for any purpose other
      // than hiding something visually while keeping it focusable.
      if ((style.clip && style.clip !== 'auto') || (style.clipPath || '').indexOf('inset(50%') !== -1) {
        return false
      }
    }

    return true
  }

  /** `outer.contains(node)` that also follows slots and shadow hosts. */
  const holds = (outer: Element, node: Element): boolean => {
    for (let at: Element | null = node; at;) {
      if (at === outer) {
        return true
      }

      at = climb(at)
    }

    return false
  }

  /** Inside an `aria-hidden` or `inert` subtree. */
  const withheld = (el: Element): boolean => {
    let off = unusable.get(el)

    if (off === undefined) {
      const up = secrets.above(el)

      off =
        Element.prototype.matches.call(el, '[aria-hidden="true"], [inert], hermes-annotate') || (!!up && withheld(up))
      unusable.set(el, off)
    }

    return off
  }

  /** `above`, but not out of the frame: coordinates stop at its edge. */
  const climb = (el: Element): Element | null => {
    const up = secrets.above(el)

    return up && up.ownerDocument === el.ownerDocument ? up : null
  }

  const styleOf = (el: Element) => (viewOf(el) || win!).getComputedStyle(el)

  const scrolls = (el: Element, style: CSSStyleDeclaration): boolean => {
    // The page's own scrolling can be written on either of these two.
    if (el.tagName === 'HTML' || (el.tagName === 'BODY' && el === el.ownerDocument.scrollingElement)) {
      return false
    }

    return /auto|scroll/.test(style.overflowX + style.overflowY)
  }

  /** The boxes `el` scrolls inside of, innermost first, and whether it moves
   *  with the page. Something fixed does not; something absolute skips the
   *  boxes between it and what it is placed against. */
  const scrollers = (el: Element): { boxes: Element[]; page: boolean } => {
    const found: Element[] = []
    let position = secrets.boxless(el) ? 'static' : styleOf(el).position

    for (let at = climb(el); at && position !== 'fixed'; at = climb(at)) {
      const style = styleOf(at)

      // Without a box there is nothing to scroll in or to be placed against.
      if (style.display === 'contents' || (position === 'absolute' && style.position === 'static')) {
        continue
      }

      if (scrolls(at, style)) {
        found.push(at)
      }

      position = style.position
    }

    return { boxes: found, page: position !== 'fixed' }
  }

  /** Placed where no scroll reaches: before the start of the page, or of the
   *  box it scrolls in. The other half of the sr-only trick (`left: -9999px`). */
  const parked = (el: Element): boolean => {
    const { boxes: around, page } = scrollers(el)
    const view = page ? viewOf(el) : null
    let rect = rectOf(el)

    for (const box of around) {
      const edge = box.getBoundingClientRect()
      const down = rect.bottom - edge.top
      const along = rect.right - edge.left

      if ((down <= 0 && down + box.scrollTop <= 0) || (along <= 0 && along + box.scrollLeft <= 0)) {
        return true
      }

      if (down <= 0 || along <= 0 || rect.top >= edge.bottom || rect.left >= edge.right) {
        rect = edge
      }
    }

    return (
      (rect.bottom <= 0 && rect.bottom + (view ? view.scrollY : 0) <= 0) ||
      (rect.right <= 0 && rect.right + (view ? view.scrollX : 0) <= 0)
    )
  }

  /** Does `over` belong to a bar that stays put while `el` can still be
   *  scrolled out from under it? A cookie wall over the middle does not count. */
  const slidesOut = (el: Element, over: Element): boolean => {
    let bar: Element | null = over

    while (bar && (secrets.boxless(bar) || !/fixed|sticky/.test(styleOf(bar).position))) {
      bar = climb(bar)
    }

    const { boxes: around, page } = scrollers(el)
    const box = around[0] || (page ? el.ownerDocument.scrollingElement : null)

    if (!bar || !box || holds(bar, el)) {
      return false
    }

    const rect = rectOf(el)
    const edge = bar.getBoundingClientRect()
    const top = around[0] ? box.getBoundingClientRect().top : 0
    const middle = top + box.clientHeight / 2
    // What is still to come below: how far the contents reach past the view.
    const content = boxes(drawnIn(around[0] ? box : el.ownerDocument.body))
    const end = Math.max(...content.map(node => node.getBoundingClientRect().bottom))

    return edge.bottom <= middle
      ? box.scrollTop + 1 >= edge.bottom - rect.top
      : edge.top >= middle && end - top - box.clientHeight + 1 >= rect.bottom - edge.top
  }

  /** Something else is where `el`'s middle should be. Is that only for want of
   *  a scroll: the box it sits in is scrolled away from it, or a bar is over it? */
  const uncovers = (el: Element, over: Element | null, x: number, y: number): boolean => {
    const box = scrollers(el).boxes.find(at => {
      const edge = at.getBoundingClientRect()

      return x < edge.left || y < edge.top || x >= edge.right || y >= edge.bottom
    })

    if (box) {
      const edge = box.getBoundingClientRect()

      return edge.width >= 3 && edge.height >= 3 && !parked(el) && buried(box, edge) !== true
    }

    return !!over && slidesOut(el, over)
  }

  /** Is the point under `el`'s middle something other than `el`, in its own
   *  frame or in a frame around it? `scroll` when a scroll settles that. A
   *  point outside a frame's view is taken on trust. */
  const buried = (el: Element, rect: DOMRect): 'scroll' | boolean => {
    let midX = rect.left + rect.width / 2
    let midY = rect.top + rect.height / 2

    for (let at: Element | null = el; at;) {
      const view = viewOf(at)

      // Hit-test in the element's own tree: the document answers with the
      // shadow host for anything inside one, which would read as buried.
      const scope = at.getRootNode() as Document
      const hit = typeof scope.elementFromPoint === 'function' ? scope : at.ownerDocument

      if (
        typeof hit.elementFromPoint !== 'function' ||
        !view ||
        midX < 0 ||
        midY < 0 ||
        midX >= view.innerWidth ||
        midY >= view.innerHeight
      ) {
        return false
      }

      const over = hit.elementFromPoint(midX, midY)

      if (!over || !(over === at || at.contains(over) || over.contains(at) || holds(at, over) || holds(over, at))) {
        return uncovers(at, over, midX, midY) ? 'scroll' : true
      }

      const frame = frameOf(at)

      if (frame) {
        const up = lift(frame)

        midX = up.left + midX * up.wide
        midY = up.top + midY * up.tall
      }

      at = frame
    }

    return false
  }

  const drawn = (el: Element): boolean => {
    for (let one: Element | null = el; one; one = frameOf(one)) {
      const spot = stand(one)

      if (!spot) {
        return false
      }

      const at = spot.by
      const seen = (at as Element & { checkVisibility?: (opts: object) => boolean }).checkVisibility
      const view = viewOf(at)
      const style = view && view.getComputedStyle ? view.getComputedStyle(at) : null
      const { rect } = spot
      // Pages lay a see-through one of these over the button they draw.
      const checkOpacity = !(one === el && /^(checkbox|file|radio)$/.test((el as HTMLInputElement).type))

      if (
        (typeof seen === 'function' && !seen.call(at, { checkOpacity, checkVisibilityCSS: true })) ||
        (style &&
          (style.display === 'none' || style.visibility === 'hidden' || (checkOpacity && style.opacity === '0'))) ||
        (!rect.width && !rect.height) ||
        withheld(one) ||
        parked(one)
      ) {
        return false
      }
    }

    return true
  }

  /** Are the frames around `el` themselves there to be seen? */
  const framed = (el: Element): '' | 'now' | 'scroll' => {
    const frame = frameOf(el)

    if (!frame) {
      return 'now'
    }

    let ok = frames.get(frame)

    if (ok === undefined) {
      const own = placed({ by: frame, el: frame, rect: frame.getBoundingClientRect() })
      const around = own && framed(frame)

      ok = own === 'now' ? around : around && own
      frames.set(frame, ok)
    }

    return ok
  }

  /** Everything `reach` asks except whether something covers it. */
  const placed = ({ by, el, rect }: Stand): '' | 'now' | 'scroll' => {
    if (!shown(by)) {
      return ''
    }

    // Things the page itself declares are not for interacting with, neither of
    // which shows up in a computed style or a bounding box: an aria-hidden
    // subtree is invisible to every other assistive client, and `inert` cannot
    // be clicked at all. Disabled controls are deliberately NOT filtered here —
    // they stay in the inventory so the agent is told a button is disabled
    // rather than hunting for one that appears not to exist.
    if (withheld(el)) {
      return ''
    }

    // Bigger than the 1px box sr-only collapses to. Nothing a person can aim at
    // is 2px across, and admitting those is what put the cursor in the corner:
    // they cluster at the document origin, so they sort to the FRONT of the
    // inventory and the agent reaches for one as the first thing on the page.
    if (rect.width < 3 || rect.height < 3) {
      return ''
    }

    // Below the fold is fine — we scroll to it. So is what was scrolled past,
    // unless it was put off the LEFT or the TOP of the page to begin with.
    return rect.right > 0 && rect.bottom > 0 ? 'now' : parked(el) ? '' : 'scroll'
  }

  const spots = makeSpots(secrets, { holds, outward, rectOf })

  const reach = (el: Element): '' | 'now' | 'scroll' => {
    const at = stand(el)
    const own = at && placed(at)
    const around = own && framed(el)

    if (!at || !around) {
      return ''
    }

    // Occlusion, and the last filter for a reason: everything above is cheap
    // and this one forces layout. If the middle of the element is on screen,
    // whatever the browser reports at that point has to BE this element, its
    // own descendant (an icon inside a link) included. If not, some other part
    // of it may still take a click; see `spots.ts`. One with no such part is
    // buried under a cookie wall, or a transparent layer the page put on top:
    // exactly the targets the agent aims at and then misses. Elements out of
    // view cannot be hit-tested from here, so they are taken on trust and land
    // back in this function after the scroll.
    const middle = buried(at.el, at.rect)
    const under = middle === true ? !spots.find(at.el).at : middle

    return under === true ? '' : under || own === 'scroll' || around === 'scroll' ? 'scroll' : 'now'
  }

  const visible = (el: Element): boolean => reach(el) !== ''

  return { bring, drawn, holds, live, onScreen, outward, place, reach, rectOf, shown, spots, visible }
}
