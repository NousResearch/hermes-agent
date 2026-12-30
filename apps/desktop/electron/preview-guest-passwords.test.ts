// @vitest-environment jsdom
import { afterEach, beforeAll, expect, test } from 'vitest'

import { installGuestPasswords } from './preview-guest-passwords'

const VALUE = 'correct horse'

/** Ask the way the engine does (`wasPasswordBox` in src/lib/preview-secret.ts). */
const known = (field: Element) =>
  !field.dispatchEvent(new CustomEvent('hermes-was-password', { cancelable: true, composed: true }))

const add = (html: string, parent: Element | ShadowRoot = document.body) => {
  parent.innerHTML = html

  return parent.querySelector('input')!
}

/** The user presses somewhere, as on "Show password". */
const press = (at: Element) => at.dispatchEvent(new Event('pointerdown', { bubbles: true, composed: true }))

const fill = (field: HTMLInputElement, value = VALUE) => {
  field.dispatchEvent(new Event('focusin', { bubbles: true, composed: true }))
  field.dispatchEvent(new Event('beforeinput', { bubbles: true, composed: true }))
  field.value = value
}

beforeAll(() => installGuestPasswords(window))
afterEach(() => document.body.replaceChildren())

test('remembers a box the page itself switched to plain text', () => {
  const box = add('<input type=password><input id=other>')
  box.type = 'text'

  expect(known(box)).toBe(true)
  expect(known(document.getElementById('other')!)).toBe(false)
})

test('knows the text field that took the place of a password box, also once it is typed into', () => {
  const box = add('<input type=password id=pw>')
  fill(box)
  press(document.body)
  const shown = add('<section><input type=text></section>')
  shown.value = VALUE

  expect(known(shown)).toBe(true)
  shown.value = 'changed since'
  expect(known(shown)).toBe(true)

  // Still empty when it was swapped: the same place under the same name.
  add('<input type=password name=pin><input name=user>')
  press(document.body)
  const next = add('<input type=text name=pin><input name=user>')
  fill(next, '9')

  expect(known(next)).toBe(true)
  expect(known(document.getElementsByName('user')[0])).toBe(false)
})

test('knows both fields where a page keeps one for each state', () => {
  const box = add('<input type=password><input id=shown><input id=search>')
  const [shown, search] = ['shown', 'search'].map(id => document.getElementById(id) as HTMLInputElement)
  box.value = shown.value = VALUE
  search.value = 'forgot password'

  expect([shown, search].map(known)).toEqual([true, false])
})

test('hears of a change inside a component, and in a blank frame the page fills itself', async () => {
  const host = document.body.appendChild(document.createElement('x-login'))
  const inner = add('<input type=password>', host.attachShadow({ mode: 'open' }))
  press(document.body)
  inner.type = 'text'

  expect(known(inner)).toBe(true)

  const frame = document.body.appendChild(document.createElement('iframe'))
  frame.dispatchEvent(new Event('load'))
  const embedded = add('<input type=password>', frame.contentDocument!.body)
  embedded.type = 'text'
  await Promise.resolve()

  expect(known(embedded)).toBe(true)
})

test('does not hide a short value that a code box happens to share, nor tell the page it was asked', () => {
  const box = add('<input type=password maxlength=1><input id=amount>')
  const amount = document.getElementById('amount') as HTMLInputElement
  box.value = amount.value = '2'
  let heard = 0
  amount.addEventListener('hermes-was-password', () => heard++)

  expect(known(amount)).toBe(false)
  expect(heard).toBe(0)
})
