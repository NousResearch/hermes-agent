/**
 * SPOTS — where a press reaches an element, if anywhere.
 *
 * The one answer to that question. `reach` asks it before it calls a control
 * covered, so the inventory and the refs in it leave out nothing that `aim`
 * could still click, and `aim` asks it for the point.
 *
 * The middle comes first. After it come spots across every part of the element
 * that is in view: a badge can sit on the middle, a clipping box can hide it, a
 * link that wraps onto a second line has a gap there.
 *
 * SELF-CONTAINMENT: see `naming.ts`. Same contract, same reason for the
 * factory shape.
 */

import type { SecretKit } from '../preview-secret'

import type { VisibilityKit } from './visibility'

export interface Point {
  x: number
  y: number
}

export interface Spot {
  /** In the element's own document's viewport. Absent when no press reaches it. */
  at?: Point
  /** What a press lands on instead, and what that covers: the element, or a
   *  frame around it. */
  cover?: { of: Element; over: Element }
}

export interface SpotsKit {
  find(el: Element): Spot
  middle(area: Area): Point
}

interface Area {
  bottom: number
  left: number
  right: number
  top: number
}

export function spotsKit(
  secrets: SecretKit,
  { holds, outward, rectOf }: Pick<VisibilityKit, 'holds' | 'outward' | 'rectOf'>
): SpotsKit {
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

  /** The parts of `el` in view, one per line for text that wraps. */
  const partsOf = (el: Element, box: Area, seen: Area): Area[] => {
    const lines = Array.from<Area>(el.getClientRects ? el.getClientRects() : [])

    return (lines.length === 1 ? lines : [...lines, box])
      .map(line => ({
        bottom: Math.min(line.bottom, seen.bottom),
        left: Math.max(line.left, seen.left),
        right: Math.min(line.right, seen.right),
        top: Math.max(line.top, seen.top)
      }))
      .filter(part => part.right - part.left >= 1 && part.bottom - part.top >= 1)
  }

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

  const hitIn = (el: Element, spot: Point): Element | null => {
    // Inside a shadow root the document only answers with the root's host.
    const root = el.getRootNode() as Document
    const at = typeof root.elementFromPoint === 'function' ? root : el.ownerDocument

    return at.elementFromPoint(spot.x, spot.y)
  }

  const find = (el: Element): Spot => {
    const box = rectOf(el)
    const centre = middle(box)
    const view = el.ownerDocument.defaultView

    if (!view) {
      return { at: centre }
    }

    // An image map's area is hit-tested as its image.
    if (typeof el.ownerDocument.elementFromPoint !== 'function' || el.tagName === 'AREA') {
      const [part] = partsOf(el, box, windowOnto(el, view))

      return { at: part ? middle(part) : centre }
    }

    // The same few things turn up under every spot, and what one of them is to
    // `el` takes a walk through what is around it.
    const judged = new Map<Element | null, ReturnType<typeof landsOn>>()

    /** What a press at `spot` lands on, in `el`'s own document and then in each
     *  one around it. */
    const press = (spot: Point): { lands: ReturnType<typeof landsOn>; of: Element; over: Element | null } => {
      const over = hitIn(el, spot)
      const lands = judged.get(over) || landsOn(over, el)

      judged.set(over, lands)

      if (lands === 'el' || lands === 'around') {
        for (let up = outward(el, spot.x, spot.y); up; up = outward(up.frame, up.x, up.y)) {
          const hit = hitIn(up.frame, up)

          if (hit !== up.frame) {
            return { lands: hit ? 'over' : 'none', of: up.frame, over: hit }
          }
        }
      }

      return { lands, of: el, over }
    }

    if (press(centre).lands === 'el') {
      return { at: centre }
    }

    // Failing the element itself, the box it sits in will do; see `serves`.
    let around: Point | undefined
    let cover: Spot['cover']

    for (const part of partsOf(el, box, windowOnto(el, view))) {
      for (const spot of spotsIn(part)) {
        const { lands, of, over } = press(spot)

        if (lands === 'el') {
          return { at: spot }
        }

        around = around || (lands === 'around' ? spot : undefined)
        cover = cover || (lands === 'over' && over ? { of, over } : undefined)
      }
    }

    return around ? { at: around } : { cover }
  }

  return { find, middle }
}
