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
 * An element in a same-site frame is hit-tested in its own document and then in
 * every document around it, where something may lie over the frame. What is
 * around or inside an element is asked of `secrets`, which follows slots.
 *
 * SELF-CONTAINMENT: see `naming.ts`. Same contract, same reason for the
 * factory shape.
 */

import type { SecretKit } from '../preview-secret'

import type { NamingKit } from './naming'
import type { TargetsKit } from './targets'
import type { VisibilityKit } from './visibility'

interface Point {
  x: number
  y: number
}

/** `x` and `y` are in the TOP document's viewport, where real input is aimed. */
export interface AimSpot extends Point {
  /** Why no spot reaches the element, as in 'is covered by …'. Absent = one does. */
  blocked?: string
  /** The same spot in the element's own document's viewport. */
  own: Point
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

export function aimKit(
  doc: Document,
  secrets: SecretKit,
  naming: NamingKit,
  visibility: VisibilityKit,
  targets: TargetsKit
): AimKit {
  const { holds, outward, rectOf } = visibility
  const win = doc.defaultView

  /** What `el` is drawn inside of, up to the edge of its own document. */
  const climb = (el: Element): Element | null => {
    const up = secrets.above(el)

    return up && up.ownerDocument === el.ownerDocument ? up : null
  }

  /** `closest`, also out of slots and components. */
  const upTo = (el: Element, selector: string): Element | null => {
    let at: Element | null = el

    while (at && !Element.prototype.matches.call(at, selector)) {
      at = climb(at)
    }

    return at
  }

  const middle = (area: Area): Point => ({
    x: Math.round((area.left + area.right) / 2),
    y: Math.round((area.top + area.bottom) / 2)
  })

  /** The window, cut down by every ancestor that clips `el`. */
  const windowOnto = (el: Element, view: Window): Area => {
    const { body, documentElement } = el.ownerDocument
    const seen = { bottom: view.innerHeight, left: 0, right: view.innerWidth, top: 0 }

    if (view.getComputedStyle(el).position === 'fixed') {
      return seen
    }

    for (let up = climb(el); up && up !== body && up !== documentElement; up = climb(up)) {
      const style = view.getComputedStyle(up)

      // Without a box, as a slot is, there is nothing to clip with.
      if (style.display === 'contents') {
        continue
      }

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

  /** A selector that leads to `el` itself, by the rule for every selector the
   *  agent is told, and that nothing else matches; or ''. Its steps are parents in the markup, as in CSS. */
  const selectorOf = (el: Element): string => {
    const tree = secrets.plant(doc)
    let path = ''

    for (let at: Element | null = el; at; at = at.parentElement) {
      const { localName, parentNode } = at
      const twins = Array.from(parentNode ? parentNode.children : []).filter(one => one.localName === localName)
      const nth = twins.length > 1 ? ':nth-of-type(' + (twins.indexOf(at) + 1) + ')' : ''
      const rest = path ? ' > ' + path : ''
      const named = naming.selectorFor(at)

      path = naming.cssEscape(localName) + nth + rest

      for (const selector of [named && named + rest, path]) {
        if (selector && targets.leads(tree, selector, el) && secrets.search(tree, selector).length === 1) {
          return selector
        }
      }
    }

    return ''
  }

  /** The elements matching `selector` drawn inside `box`; null when there is too
   *  much in it to tell. */
  const drawnIn = (box: Element, selector: string): Element[] | null => {
    const found: Element[] = []
    let budget = 2000

    const take = (at: Node) => {
      const nodes = secrets.inside(at)

      for (let i = 0; i < nodes.length && budget > 0; i++) {
        budget--

        if (nodes[i].nodeType === 1) {
          if (Element.prototype.matches.call(nodes[i], selector)) {
            found.push(nodes[i] as Element)
          }

          take(nodes[i])
        }
      }
    }

    take(box)

    return budget > 0 ? found : null
  }

  /** Whether `hit` is on top of `el` for `el`'s own sake, so that a click on it
   *  is how the page means `el` to be clicked. */
  const serves = (hit: Element, el: Element): boolean => {
    const controls = 'a[href],button,input,select,textarea,summary,[role="button"],[onclick],[tabindex]'
    const style = el.ownerDocument.defaultView?.getComputedStyle(el)

    const holdsOnly = (box: Element | null): boolean =>
      !!box &&
      box !== box.ownerDocument.body &&
      box !== box.ownerDocument.documentElement &&
      !!drawnIn(box, controls)?.every(one => holds(one, el) || holds(el, one))

    // The box around it: when it is there for this one control, or when the
    // target lets the pointer through on purpose. Any other is a veil.
    if (holds(hit, el)) {
      return style?.pointerEvents === 'none' || holdsOnly(hit)
    }

    // The picture of a checkbox, drawn over the real one.
    if (/^(checkbox|radio)$/.test((el as HTMLInputElement).type || '') || (style && parseFloat(style.opacity) < 0.1)) {
      const box = climb(el)

      return !!box && holds(box, hit) && holdsOnly(box)
    }

    // A link stretched over its card, where the target is a part of the card
    // that does nothing by itself. Its own box is only the words of the link.
    const link = upTo(hit, 'a[href]')
    let card = link

    while (card && !holds(card, el)) {
      card = climb(card)
    }

    if (!link || !card || card === el.ownerDocument.body || upTo(el, controls)) {
      return false
    }

    const { x, y } = middle(rectOf(el))
    const [own, all] = [rectOf(link), rectOf(card)]

    return (
      !(own.left <= x && x <= own.right && own.top <= y && y <= own.bottom) ||
      (own.width >= all.width - 4 && own.height >= all.height - 4)
    )
  }

  /** What is in the way, by the name of the whole thing (a cookie notice rather
   *  than the bold word in its first line), and a selector for the very element
   *  a click would land on, since the page may forward that click. */
  const coverOf = (over: Element, el: Element): string => {
    let cover = over

    for (let up = climb(cover); up && !holds(up, el); up = climb(up)) {
      cover = up
    }

    const label = naming.labelOf(cover)
    const selector = selectorOf(over)

    return (
      cover.tagName.toLowerCase() +
      (label ? ' "' + label + '"' : '') +
      (selector ? ' (selector to click it: ' + selector + ')' : '')
    )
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
  const spotsIn = (part: Area): Point[] =>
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
    if (holds(el, hit) || (upTo(hit, 'label') as HTMLLabelElement | null)?.control === el) {
      return 'el'
    }

    if (!serves(hit, el)) {
      return 'over'
    }

    return holds(hit, el) ? 'around' : 'el'
  }

  /** `spot` of `el`'s own document in the top document's viewport. */
  const onTop = (el: Element, spot: Point): Point => {
    let at = spot

    for (let up = outward(el, at.x, at.y); up; up = outward(up.frame, at.x, at.y)) {
      at = { x: up.x, y: up.y }
    }

    return { x: Math.round(at.x), y: Math.round(at.y) }
  }

  const hitIn = (el: Element, spot: Point): Element | null => {
    // Inside a shadow root the document only answers with the root's host.
    const root = el.getRootNode() as Document
    const at = typeof root.elementFromPoint === 'function' ? root : el.ownerDocument

    return at.elementFromPoint(spot.x, spot.y)
  }

  /** What a press at `spot` lands on, in `el`'s own document and then in each
   *  one around it. `of` is what `hit` covers there: `el`, or a frame around it. */
  const press = (el: Element, spot: Point) => {
    const hit = hitIn(el, spot)
    const lands = landsOn(hit, el)

    if (lands === 'el' || lands === 'around') {
      for (let up = outward(el, spot.x, spot.y); up; up = outward(up.frame, up.x, up.y)) {
        const over = hitIn(up.frame, up)

        if (over !== up.frame) {
          return { hit: over, lands: over ? ('over' as const) : ('none' as const), of: up.frame, spot }
        }
      }
    }

    return { hit, lands, of: el, spot }
  }

  const aimAt = (el: Element): AimSpot => {
    const box = rectOf(el)
    const centre = middle(box)
    const answer = (own: Point, blocked?: string): AimSpot => ({ ...onTop(el, own), ...(blocked && { blocked }), own })
    const view = el.ownerDocument.defaultView

    if (!win || !view) {
      return answer(centre)
    }

    const parts = partsOf(el, box, windowOnto(el, view))

    // An image map's area is hit-tested as its image.
    if (typeof el.ownerDocument.elementFromPoint !== 'function' || el.tagName === 'AREA') {
      return answer(parts.length ? middle(parts[0]) : centre)
    }

    if (press(el, centre).lands === 'el') {
      return answer(centre)
    }

    const tried = parts.flatMap(spotsIn).map(spot => press(el, spot))

    // Failing the element itself, the box it sits in will do; see `serves`.
    const best = tried.find(({ lands }) => lands === 'el') || tried.find(({ lands }) => lands === 'around')

    if (best) {
      return answer(best.spot)
    }

    const cover = tried.find(({ lands }) => lands === 'over')

    if (cover && cover.hit) {
      return answer(centre, 'is covered by ' + coverOf(cover.hit, cover.of))
    }

    // Off the window is the caller's to report; it knows the page just scrolled.
    const { x, y } = onTop(el, centre)
    const inView = x >= 0 && y >= 0 && x <= win.innerWidth && y <= win.innerHeight

    return answer(centre, inView ? 'has no part in view to point at' : undefined)
  }

  return { aimAt }
}
