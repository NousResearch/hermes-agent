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

export interface VisibilityKit {
  /** Drawn with a size of its own, however small, see-through or covered. */
  drawn(el: Element): boolean
  /** Still on the page: attached, and so is every frame around it, each still
   *  showing the document the element belongs to. */
  live(el: Element): boolean
  /** In the viewport right now, and not a page-sized wrapper. */
  onScreen(el: Element): boolean
  /** The element's box in the TOP document's viewport, which is where real
   *  input is aimed. Its own rect stops at the edge of the frame it is in. */
  place(el: Element): { height: number; left: number; top: number; width: number }
  /** Painted at all, ancestors included. */
  shown(el: Element): boolean
  /** Painted, reachable, big enough to aim at, and not buried. With
   *  `scrolled`, also when it was scrolled past: a scroll brings it back. */
  visible(el: Element, scrolled?: boolean): boolean
}

/** Build the visibility tests against one document and its view. */
export function visibilityKit(doc: Document, win: null | Window): VisibilityKit {
  // Frames already judged. A kit lives for one trip into the page, and an
  // embedded form asks about the same frame once per control.
  const frames = new Map<Element, boolean>()

  const viewOf = (el: Element) => (el.ownerDocument === doc ? win : el.ownerDocument.defaultView)

  /** The frame `el`'s document is shown in, or null in the top document. */
  const frameOf = (el: Element): HTMLElement | null => {
    const view = el.ownerDocument === doc ? null : el.ownerDocument.defaultView

    return view ? (view.frameElement as HTMLElement | null) : null
  }

  const live = (el: Element): boolean => {
    for (let at = el; at.isConnected; ) {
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

  const place = (el: Element) => {
    const box = el.getBoundingClientRect()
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
      const seen = at.getBoundingClientRect()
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
    for (let at: Element | null = node; at; ) {
      if (at === outer) {
        return true
      }

      const root = Node.prototype.getRootNode.call(at) as ShadowRoot

      at = at.assignedSlot || at.parentElement || (root.nodeType === 11 ? root.host : null)
    }

    return false
  }

  /** Inside an `aria-hidden` or `inert` subtree. `closest` stops at a shadow
   *  root, so ask again from each host. */
  const withheld = (el: Element): boolean => {
    for (let at: Element | null = el; at; ) {
      if (at.closest('[aria-hidden="true"], [inert]')) {
        return true
      }

      const root = Node.prototype.getRootNode.call(at) as ShadowRoot

      at = root.nodeType === 11 ? root.host : null
    }

    return false
  }

  /** Is the point under `el`'s middle really `el`, in its own frame and in
   *  every frame around it? A point outside a frame's view is taken on trust. */
  const buried = (el: Element, rect: DOMRect): boolean => {
    let midX = rect.left + rect.width / 2
    let midY = rect.top + rect.height / 2

    for (let at: Element | null = el; at; ) {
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
        return true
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
    for (let at: Element | null = el; at; at = frameOf(at)) {
      const seen = (at as Element & { checkVisibility?: (opts: object) => boolean }).checkVisibility
      const view = viewOf(at)
      const style = view && view.getComputedStyle ? view.getComputedStyle(at) : null
      const rect = at.getBoundingClientRect()

      if (
        (typeof seen === 'function' && !seen.call(at, { checkVisibilityCSS: true })) ||
        (style && (style.display === 'none' || style.visibility === 'hidden')) ||
        (!rect.width && !rect.height)
      ) {
        return false
      }
    }

    return true
  }

  /** Are the frames around `el` themselves there to be seen? */
  const framed = (el: Element, scrolled?: boolean): boolean => {
    const frame = frameOf(el)

    if (!frame) {
      return true
    }

    let ok = scrolled ? undefined : frames.get(frame)

    if (ok === undefined) {
      ok = solid(frame, scrolled) && framed(frame, scrolled)

      if (!scrolled) {
        frames.set(frame, ok)
      }
    }

    return ok
  }

  /** Everything `visible` asks except whether something covers it. */
  const solid = (el: Element, scrolled?: boolean): boolean => {
    if (!shown(el)) {
      return false
    }

    // Things the page itself declares are not for interacting with, neither of
    // which shows up in a computed style or a bounding box: an aria-hidden
    // subtree is invisible to every other assistive client, and `inert` cannot
    // be clicked at all. Disabled controls are deliberately NOT filtered here —
    // they stay in the inventory so the agent is told a button is disabled
    // rather than hunting for one that appears not to exist.
    if (withheld(el)) {
      return false
    }

    const rect = el.getBoundingClientRect()
    const view = scrolled ? viewOf(el) : null

    // Below the fold is fine — we scroll to it. Off to the LEFT or ABOVE is the
    // other half of the sr-only trick (`left: -9999px`, `top: -9999px`) and
    // scrolling never brings those back.
    if (rect.right + (view ? view.scrollX : 0) <= 0 || rect.bottom + (view ? view.scrollY : 0) <= 0) {
      return false
    }

    // Bigger than the 1px box sr-only collapses to. Nothing a person can aim at
    // is 2px across, and admitting those is what put the cursor in the corner:
    // they cluster at the document origin, so they sort to the FRONT of the
    // inventory and the agent reaches for one as the first thing on the page.
    return rect.width >= 3 && rect.height >= 3
  }

  const visible = (el: Element, scrolled?: boolean): boolean =>
    solid(el, scrolled) &&
    framed(el, scrolled) &&
    // Occlusion, and the last filter for a reason: everything above is cheap
    // and this one forces layout. If the middle of the element is on screen,
    // whatever the browser reports at that point has to BE this element — its
    // own descendant (an icon inside a link) or the box it paints inside are
    // fine, anything else means it is buried under a sticky header, a cookie
    // wall, or a transparent layer the page put on top. Those are exactly the
    // targets the agent aims at and then misses. Elements below the fold cannot
    // be hit-tested from here, so they are taken on trust and land back in this
    // function after the scroll.
    !buried(el, el.getBoundingClientRect())

  return { drawn, live, onScreen, place, shown, visible }
}
