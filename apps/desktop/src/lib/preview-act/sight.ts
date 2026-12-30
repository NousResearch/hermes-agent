/**
 * SIGHT — the inventory: what on the page can be used, what each thing is
 * called and what state it is in. Handles are assigned later, by `survey`.
 *
 * SELF-CONTAINMENT: see `naming.ts`. Same contract, same reason for the
 * factory shape.
 */

import type { SecretKit } from '../preview-secret'

import type { ClickOnlyKit } from './click-only'
import type { DropdownKit } from './dropdown'
import type { NamingKit } from './naming'
import type { PreviewElement } from './types'
import type { VisibilityKit } from './visibility'

interface Sight {
  elements: PreviewElement[]
  /** What is on screen now, for the overlay to outline. */
  field: Element[]
  nodes: Element[]
}

export interface SightKit {
  look(max: number): Sight
}

export function sightKit(
  doc: Document,
  secrets: SecretKit,
  naming: NamingKit,
  visibility: VisibilityKit,
  dropdown: DropdownKit,
  clickOnly: ClickOnlyKit
): SightKit {
  const { labelOf, selectorFor, stateOf, valueOf } = naming
  const { plant, search } = secrets
  const { onScreen, reach } = visibility
  // How many nodes the OVERLAY may draw, as opposed to how many the agent gets
  // told about. Far higher, because an extra mark costs one rect read where an
  // extra inventory row costs tokens on every single call.
  const maxMarks = 600

  /** Walk the page and hand back what is interactable, in document order. The
   *  handles are assigned afterwards, by `survey`. */
  const look = (max: number): Sight => {
    const field: Element[] = []
    // `at` is the place in the page's own order, which the answer keeps.
    const found: { at: number; el: Element; entry: PreviewElement }[] = []

    const known =
      'a[href], button, input:not([type="hidden"]), select, textarea, summary, label[for], ' +
        '[role="button"], [role="link"], [role="checkbox"], [role="radio"], [role="tab"], ' +
        '[role="menuitem"], [role="switch"], [role="option"], [role="combobox"], [role="searchbox"], ' +
        '[role="textbox"], [contenteditable=""], [contenteditable="true"], [onclick], ' +
        '[tabindex]:not([tabindex="-1"])'

    const tree = plant(doc)
    const candidates = search(tree, known)

    const take = (el: Element, at: number, inView: boolean) => {
      // Drawable from here on. The two lists diverge deliberately: the field is
      // what is on screen to be outlined, the inventory is what the agent can
      // name and reach — which includes things below the fold it will scroll to.
      if (inView && field.length < maxMarks && onScreen(el)) {
        field.push(el)
      }

      if (found.length >= max) {
        return
      }

      const tag = el.tagName.toLowerCase()

      const role =
        el.getAttribute('role') || (tag === 'input' ? 'input:' + ((el as HTMLInputElement).type || 'text') : tag)

      const label = labelOf(el)
      const value = valueOf(el)

      // A control with neither a label nor a value is not addressable in prose
      // — the agent could not tell it apart from its unlabelled neighbours.
      // It is also the one case a durable handle cannot be minted for, since
      // there would be nothing to name it after and nothing to re-find it by,
      // so dropping it here keeps every handle we DO mint anchorable.
      if (!label && !value) {
        return
      }

      const entry: PreviewElement = {
        label,
        // Filled in by `survey`, which is what knows whether this element
        // already has a handle.
        ref: '',
        role
      }

      const selector = selectorFor(el)

      if (selector) {
        entry.selector = selector
      }

      if ((el as HTMLInputElement).disabled || el.getAttribute('aria-disabled') === 'true') {
        entry.disabled = true
      }

      const state = value || stateOf(el, at >= candidates.length)

      if (state) {
        entry.value = state
      }

      dropdown.list(el, entry)
      found.push({ at, el, entry })
    }

    const later: number[] = []

    for (let at = 0; at < candidates.length && (found.length < max || field.length < maxMarks); at++) {
      const reached = reach(candidates[at])

      if (reached === 'now') {
        take(candidates[at], at, true)
      } else if (reached) {
        later.push(at)
      }
    }

    // After the ordinary controls, and only for the room they left: a page that
    // puts a hand cursor on everything must not push out what is surely one.
    clickOnly
      .find(tree, known, max - found.length)
      .forEach((el, nth) => take(el, candidates.length + nth, reach(el) === 'now'))

    // What takes a scroll to see comes last for the room, so that on a page with
    // more controls than fit, the ones in front of the reader are the ones told.
    for (const at of later) {
      take(candidates[at], at, false)
    }

    found.sort((a, b) => a.at - b.at)

    return { elements: found.map(one => one.entry), field, nodes: found.map(one => one.el) }
  }

  return { look }
}
