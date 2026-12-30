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
   *  `known`. */
  find(tree: PageTree, known: string, room: number): Element[]
}

export function clickOnlyKit(naming: NamingKit, secrets: SecretKit, visibility: VisibilityKit): ClickOnlyKit {
  const most = 40

  /** Is there anything to `el` besides the ordinary controls inside it? They
   *  are listed already, so a box around them would only repeat them. */
  const adds = (el: Element, known: string): boolean => {
    const inner = el.querySelectorAll(known)

    if (el.tagName === 'LABEL' && (el as HTMLLabelElement).control) {
      return false
    }

    let left = naming.labelOf(el)

    for (let i = 0; i < inner.length && left; i++) {
      left = left.replace(naming.labelOf(inner[i]), '')
    }

    return /[^\s…]/.test(left)
  }

  const find = (tree: PageTree, known: string, room: number): Element[] => {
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

      if ((up && hands.has(up)) || el.tagName === 'BODY' || el.tagName === 'HTML' || el.closest(known)) {
        continue
      }

      if (adds(el, known) && visibility.visible(el)) {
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
