/**
 * AIM — where to put the pointer so that a click reaches this element.
 *
 * `spots.ts` finds the spot; this puts it where real input is aimed. When no spot
 * reaches the element, the answer says what is in the way instead of offering
 * one that would click that.
 *
 * SELF-CONTAINMENT: see `naming.ts`. Same contract, same reason for the
 * factory shape.
 */

import type { SecretKit } from '../preview-secret'

import type { NamingKit } from './naming'
import type { Point } from './spots'
import type { TargetsKit } from './targets'
import type { VisibilityKit } from './visibility'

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

export function aimKit(
  doc: Document,
  secrets: SecretKit,
  naming: NamingKit,
  visibility: VisibilityKit,
  targets: TargetsKit
): AimKit {
  const { holds, outward, rectOf, spots } = visibility
  const win = doc.defaultView

  /** What `el` is drawn inside of, up to the edge of its own document. */
  const climb = (el: Element): Element | null => {
    const up = secrets.above(el)

    return up && up.ownerDocument === el.ownerDocument ? up : null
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

  /** `spot` of `el`'s own document in the top document's viewport. */
  const onTop = (el: Element, spot: Point): Point => {
    let at = spot

    for (let up = outward(el, at.x, at.y); up; up = outward(up.frame, at.x, at.y)) {
      at = { x: up.x, y: up.y }
    }

    return { x: Math.round(at.x), y: Math.round(at.y) }
  }

  const aimAt = (el: Element): AimSpot => {
    const { at, cover } = spots.find(el)
    const centre = spots.middle(rectOf(el))
    const answer = (own: Point, blocked?: string): AimSpot => ({ ...onTop(el, own), ...(blocked && { blocked }), own })

    if (at || !win) {
      return answer(at || centre)
    }

    if (cover) {
      return answer(centre, 'is covered by ' + coverOf(cover.over, cover.of))
    }

    // Off the window is the caller's to report; it knows the page just scrolled.
    const { x, y } = onTop(el, centre)
    const inView = x >= 0 && y >= 0 && x <= win.innerWidth && y <= win.innerHeight

    return answer(centre, inView ? 'has no part in view to point at' : undefined)
  }

  return { aimAt }
}
