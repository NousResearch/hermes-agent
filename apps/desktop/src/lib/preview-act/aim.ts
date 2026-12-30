/**
 * AIM — where to put the pointer so that a click reaches this element.
 *
 * The middle of an element's box is often not the element: a page wider than
 * the pane puts it past the edge, a scrolling or clipping container hides it, a
 * badge sits on it, a link that wraps onto a second line has a gap there. So
 * the middle is only the first place tried; after it come spots across every
 * part of the element that is in view. When none of them reaches the element,
 * the answer says what is in the way instead of offering a spot that would
 * click that.
 *
 * SELF-CONTAINMENT: see `naming.ts`. Same contract, same reason for the
 * factory shape.
 */

import type { NamingKit } from './naming'

export interface AimSpot {
  /** Why no spot reaches the element, as in 'is covered by …'. Absent = one does. */
  blocked?: string
  x: number
  y: number
}

export interface AimKit {
  aimAt(el: Element): AimSpot
}

interface Area {
  bottom: number
  left: number
  right: number
  top: number
}

export function aimKit(doc: Document, win: null | Window, naming: NamingKit): AimKit {
  const middle = (area: Area) => ({
    x: Math.round((area.left + area.right) / 2),
    y: Math.round((area.top + area.bottom) / 2)
  })

  /** The window, cut down by every ancestor that clips `el`. */
  const windowOnto = (el: Element, view: Window): Area => {
    const seen = { bottom: view.innerHeight, left: 0, right: view.innerWidth, top: 0 }

    if (view.getComputedStyle(el).position === 'fixed') {
      return seen
    }

    for (let up = el.parentElement; up && up !== doc.body && up !== doc.documentElement; up = up.parentElement) {
      const style = view.getComputedStyle(up)
      const box = up.getBoundingClientRect()

      if ((style.overflowX || style.overflow || 'visible') !== 'visible') {
        seen.left = Math.max(seen.left, box.left)
        seen.right = Math.min(seen.right, box.right)
      }

      if ((style.overflowY || style.overflow || 'visible') !== 'visible') {
        seen.top = Math.max(seen.top, box.top)
        seen.bottom = Math.min(seen.bottom, box.bottom)
      }

      if (style.position === 'fixed') {
        break
      }
    }

    return seen
  }

  /** The whole thing in the way, not the bit of it under the pointer: a cookie
   *  notice rather than the bold word in its first line. */
  const coverOf = (over: Element, el: Element): string => {
    let cover = over

    while (cover.parentElement && !cover.parentElement.contains(el)) {
      cover = cover.parentElement
    }

    const label = naming.labelOf(cover)
    const selector = naming.selectorFor(cover)

    return cover.tagName.toLowerCase() + (label ? ' "' + label + '"' : '') + (selector ? ' (' + selector + ')' : '')
  }

  /** The parts of `el` in view, one per line for text that wraps. */
  const partsOf = (el: Element, box: Area, seen: Area): Area[] =>
    [...Array.from(el.getClientRects ? el.getClientRects() : []), box]
      .map(line => ({
        bottom: Math.min(line.bottom, seen.bottom),
        left: Math.max(line.left, seen.left),
        right: Math.min(line.right, seen.right),
        top: Math.max(line.top, seen.top)
      }))
      .filter(part => part.right - part.left >= 1 && part.bottom - part.top >= 1)

  /** Spots across `part`, its middle first. */
  const spotsIn = (part: Area): AimSpot[] =>
    [0.5, 0.25, 0.75, 0.05, 0.95].flatMap(fx =>
      [0.5, 0.2, 0.8].map(fy => ({
        x: Math.min(Math.round(part.left + (part.right - part.left) * fx), Math.ceil(part.right) - 1),
        y: Math.min(Math.round(part.top + (part.bottom - part.top) * fy), Math.ceil(part.bottom) - 1)
      }))
    )

  /** What a press at `spot` lands on: the element, the box it sits in, or
   *  something else on top. */
  const landsOn = (hit: Element | null, el: Element): 'around' | 'el' | 'none' | 'over' => {
    if (!hit) {
      return 'none'
    }

    // A click on a control's own label is a click on the control: how a page
    // draws its own checkbox over the real one.
    if (el.contains(hit) || hit.closest('label')?.control === el) {
      return 'el'
    }

    return hit.contains(el) ? 'around' : 'over'
  }

  const aimAt = (el: Element): AimSpot => {
    const box = el.getBoundingClientRect()
    const centre = middle(box)

    if (!win) {
      return centre
    }

    // Inside a shadow root the document only answers with the root's host.
    const root = el.getRootNode() as Document
    const at = typeof root.elementFromPoint === 'function' ? root : doc
    const parts = partsOf(el, box, windowOnto(el, win))

    // An image map's area is hit-tested as its image.
    if (typeof at.elementFromPoint !== 'function' || el.tagName === 'AREA') {
      return parts.length ? middle(parts[0]) : centre
    }

    if (landsOn(at.elementFromPoint(centre.x, centre.y), el) === 'el') {
      return centre
    }

    const tried = parts.flatMap(spotsIn).map(spot => {
      const hit = at.elementFromPoint(spot.x, spot.y)

      return { hit, lands: landsOn(hit, el), spot }
    })

    // Failing the element itself, the box it sits in will do when that is what
    // takes the click: a target that lets the pointer through on purpose.
    const best = tried.find(({ lands }) => lands === 'el') || tried.find(({ lands }) => lands === 'around')

    if (best) {
      return best.spot
    }

    const cover = tried.find(({ lands }) => lands === 'over')

    if (cover && cover.hit) {
      return { ...centre, blocked: 'is covered by ' + coverOf(cover.hit, el) }
    }

    // Off the window is the caller's to report; it knows the page just scrolled.
    const inView = centre.x >= 0 && centre.y >= 0 && centre.x <= win.innerWidth && centre.y <= win.innerHeight

    return inView ? { ...centre, blocked: 'has no part in view to point at' } : centre
  }

  return { aimAt }
}
