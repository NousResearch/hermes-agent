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
import type { TargetsKit } from './targets'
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
  clickOnly: ClickOnlyKit,
  targets: TargetsKit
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

    const single =
      'a[href], button, input:not([type="hidden"]), select, textarea, summary, label[for], ' +
        '[role="button"], [role="link"], [role="checkbox"], [role="radio"], [role="tab"], ' +
        '[role="menuitem"], [role="switch"], [role="option"], [role="combobox"], [role="searchbox"], ' +
        '[role="textbox"], [role="gridcell"], [role="cell"], [contenteditable=""], [contenteditable="true"], ' +
        'td[tabindex], th[tabindex]'

    const known = single + ', [onclick], [tabindex]:not([tabindex="-1"])'

    const tree = plant(doc)
    const candidates = search(tree, known)

    // The two lists diverge deliberately: the field is what is on screen to be
    // outlined, the inventory is what the agent can name and reach — which
    // includes things below the fold it will scroll to.
    const inView = (el: Element, reached: string): boolean => {
      const seen = reached === 'now' && onScreen(el)

      if (seen && field.length < maxMarks) {
        field.push(el)
      }

      return seen
    }

    const take = (el: Element, at: number) => {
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

      if (selector && targets.leads(tree, selector, el)) {
        entry.selector = selector
      }

      if ((el as HTMLInputElement).disabled || el.getAttribute('aria-disabled') === 'true') {
        entry.disabled = true
      }

      const mode = stateOf(el, at >= candidates.length)
      // A tick box's value is its state already.
      const state = value && mode && !/^(un)?checked$/.test(value) ? value + ', ' + mode : value || mode

      if (state) {
        entry.value = state
      }

      dropdown.list(el, entry)
      found.push({ at, el, entry })
    }

    // On a page with more controls than fit, what is on screen comes first, then
    // what is further on, and last what takes a scroll back or in a box.
    const below: number[] = []
    const later: number[] = []

    for (let at = 0; at < candidates.length && (found.length < max || field.length < maxMarks); at++) {
      const reached = reach(candidates[at])

      if (inView(candidates[at], reached)) {
        take(candidates[at], at)
      } else if (reached) {
        ;(reached === 'now' ? below : later).push(at)
      }
    }

    below.forEach(at => take(candidates[at], at))

    // After the ordinary controls, and only for the room they left: a page that
    // puts a hand cursor on everything must not push out what is surely one.
    clickOnly.find(tree, known, single, max - found.length).forEach((el, nth) => {
      inView(el, reach(el))
      take(el, candidates.length + nth)
    })

    later.forEach(at => take(candidates[at], at))

    found.sort((a, b) => a.at - b.at)

    return { elements: found.map(one => one.entry), field, nodes: found.map(one => one.el) }
  }

  return { look }
}
