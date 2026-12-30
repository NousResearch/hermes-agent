/**
 * CLICK-ONLY — controls the page builds out of a plain div, span or label with
 * a click listener. Nothing in the markup says so and a listener cannot be seen
 * from a script, so the hand cursor is the sign: the page shows it to a person
 * for the same reason.
 *
 * SELF-CONTAINMENT: see `naming.ts`. Same contract, same reason for the
 * factory shape.
 */

import type { PageTree, SecretKit } from '../preview-secret'

import type { NamingKit } from './naming'
import type { VisibilityKit } from './visibility'

export interface ClickOnlyKit {
  /** Up to `room` click-only controls of a page whose ordinary ones match
   *  `known`. Those that also match `single` are one control with everything in
   *  them; the others, such as a focusable box, can hold several. */
  find(tree: PageTree, known: string, single: string, room: number): Element[]
}

export function clickOnlyKit(naming: NamingKit, secrets: SecretKit, visibility: VisibilityKit): ClickOnlyKit {
  const most = 40

  /** Is there anything to `el` besides the ordinary controls inside it? They
   *  are listed already, so a box around them would only repeat them. */
  const adds = (el: Element, known: string): boolean => {
    if (el.tagName === 'LABEL' && (el as HTMLLabelElement).control) {
      return false
    }

    let left = naming.labelOf(el)

    let budget = 500

    const without = (nodes: ArrayLike<Node>) => {
      for (let i = 0; i < nodes.length && left && budget-- > 0; i++) {
        if (nodes[i].nodeType === 1 && (nodes[i] as Element).matches(known)) {
          left = left.replace(naming.labelOf(nodes[i] as Element), '')
        } else {
          without(secrets.inside(nodes[i]))
        }
      }
    }

    without(secrets.inside(el))

    return /[^\s…]/.test(left)
  }

  const within = (el: Element, single: string): boolean => {
    for (let up = secrets.above(el); up; up = secrets.above(up)) {
      if (Element.prototype.matches.call(up, single)) {
        return true
      }
    }

    return false
  }

  const find = (tree: PageTree, known: string, single: string, room: number): Element[] => {
    const found: Element[] = []
    const hands = new Set<Element>()

    for (const el of room > 0 ? secrets.search(tree, '*') : []) {
      const view = el.ownerDocument.defaultView

      if (!view || view.getComputedStyle(el).cursor !== 'pointer') {
        continue
      }

      hands.add(el)

      // The cursor is inherited, so only the element that introduces it is the
      // control. One set on the whole page says nothing about anything on it.
      const up = secrets.above(el)

      if ((up && hands.has(up)) || el.tagName === 'BODY' || el.tagName === 'HTML' || el.matches(known)) {
        continue
      }

      if (!within(el, single) && adds(el, known) && visibility.visible(el)) {
        found.push(el)
      }

      if (found.length >= Math.min(room, most)) {
        break
      }
    }

    return found
  }

  return { find }
}
