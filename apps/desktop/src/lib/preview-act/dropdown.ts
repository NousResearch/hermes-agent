/**
 * DROPDOWN — reading and choosing the options of a native `<select>`.
 *
 * Its open menu is drawn by the browser or the OS, outside the page: no option
 * has a box to click, and keys sent to the page do not reach the menu. So the
 * options travel on the select's own inventory entry, and `type` picks one by
 * its text.
 *
 * SELF-CONTAINMENT. `dropdownKit` is stringified into the guest page beside the
 * engine (see `act-in-page.ts`), so it closes over nothing but its arguments.
 */

import type { SecretKit } from '../preview-secret'

import type { PreviewElement } from './types'

export interface DropdownKit {
  /** Select the option `text` names and tell the page. Answers with what was
   *  chosen, in words fit for the reply, or with why nothing was. */
  choose(el: Element, text: string): { chosen: string } | { error: string }
  /** Reported options as one string, to tell two looks apart. */
  keyOf(options?: string[]): string
  /** Add a select's options to its inventory entry. Does nothing for any other
   *  element, or for a select whose contents must stay on the page. */
  list(el: Element, entry: PreviewElement): void
}

export function dropdownKit(doc: Document, secrets: SecretKit): DropdownKit {
  const tied = secrets.ties(doc)
  const maxLabels = 30
  const maxLength = 60

  const tidy = (text: string) => text.trim().replace(/\s+/g, ' ')
  const labelOf = (option: HTMLOptionElement) => tidy(option.label || option.text || '')
  const clip = (text: string) => (text.length > maxLength ? text.slice(0, maxLength - 1) + '…' : text)

  const usable = (el: Element): HTMLOptionElement[] =>
    Array.from((el as HTMLSelectElement).options).filter(option => {
      const group = option.parentElement as HTMLOptGroupElement | null

      return !option.disabled && !option.hidden && !(group && group.tagName === 'OPTGROUP' && group.disabled)
    })

  /** May the agent read this dropdown's options? Not when it is, or sits
   *  inside, a secret control, nor when an option repeats what a password field
   *  tied to the dropdown or to one of its options holds. Every answer below
   *  that quotes an option asks here first. */
  const readable = (el: Element): boolean => {
    for (let up: Element | null = el; up; up = up.parentElement) {
      if (secrets.isSecretControl(up)) {
        return false
      }
    }

    const held = tied(el, true)

    return !usable(el).some(option => secrets.repeats(held, labelOf(option)) || secrets.repeats(held, option.value))
  }

  const keyOf = (options?: string[]) => (options || []).join('\n')

  const list = (el: Element, entry: PreviewElement) => {
    if (el.tagName !== 'SELECT' || !readable(el)) {
      return
    }

    const labels = usable(el).map(labelOf).filter(Boolean)

    if (labels.length) {
      entry.options = labels.slice(0, maxLabels).map(clip)
    }

    if (labels.length > maxLabels) {
      entry.moreOptions = labels.length - maxLabels
    }
  }

  /** The options `text` names, by the strictest reading that names any. */
  const matching = (options: HTMLOptionElement[], text: string) => {
    // A long label is reported cut short, and comes back the same way.
    const wanted = tidy(text).replace(/…$/, '')
    const lower = wanted.toLowerCase()

    const readings: ((option: HTMLOptionElement) => boolean)[] = [
      option => labelOf(option) === wanted,
      option => option.value === text,
      option => labelOf(option).toLowerCase() === lower,
      option => !!lower && labelOf(option).toLowerCase().indexOf(lower) === 0
    ]

    for (const reading of readings) {
      const hits = options.filter(reading)

      if (hits.length) {
        return hits
      }
    }

    return []
  }

  const refuse = (el: Element, text: string, hits: HTMLOptionElement[]) => {
    const what = hits.length ? 'Several options match "' + text + '"' : 'No option matches "' + text + '"'

    if (!readable(el)) {
      return { error: what + ', so nothing was chosen.' }
    }

    const shown = usable(el)

    // Options that share a label can still be told apart by value.
    const lower = tidy(text).toLowerCase()
    const near = shown.filter(option => labelOf(option).toLowerCase().indexOf(lower) !== -1)

    const listed = hits.length
      ? hits.map(option => clip(labelOf(option)) + ' (value "' + clip(option.value) + '")')
      : (near.length ? near : shown).map(option => clip(labelOf(option))).filter(Boolean)

    const rest = listed.length - maxLabels

    return {
      error:
        what +
        ', so nothing was chosen. Use type with one of these: ' +
        listed.slice(0, maxLabels).join(' | ') +
        (rest > 0 ? ' | and ' + rest + ' more' : '')
    }
  }

  const choose = (el: Element, text: string) => {
    const select = el as HTMLSelectElement
    const hits = matching(usable(select), text)

    if (!hits.length || hits.some(option => option.value !== hits[0].value)) {
      return refuse(select, text, hits)
    }

    // Worded before the page hears of the choice: its handlers can unmark the
    // dropdown or rewrite its options.
    const chosen = readable(select) ? '"' + (labelOf(hits[0]) || hits[0].value) + '"' : 'an option'

    // An earlier click may have left the menu open over the page; a select
    // closes its own menu when it loses focus.
    select.blur()
    select.focus()

    if (!hits[0].selected) {
      // On a multiple select this adds to what is already chosen.
      hits[0].selected = true
      select.dispatchEvent(new Event('input', { bubbles: true }))
      select.dispatchEvent(new Event('change', { bubbles: true }))
    }

    return { chosen }
  }

  return { choose, keyOf, list }
}
