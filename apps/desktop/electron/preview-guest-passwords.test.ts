// @vitest-environment jsdom
import { afterEach, beforeAll, describe, expect, test, vi } from 'vitest'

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

const settled = () => Promise.resolve()

beforeAll(() => {
  vi.useFakeTimers()
  installGuestPasswords(window)
})

// Until nothing can take over from this test's boxes any more.
afterEach(async () => {
  document.body.replaceChildren()
  await settled()
  vi.advanceTimersByTime(5000)
})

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

/** The reveal, as a page draws it: what was there, what the user had typed, what
 *  comes instead, and what that field shows when it arrives. */
const swaps: [name: string, was: string, typed: string, now: string, shows: string][] = [
  [
    'three characters, same id, new parent',
    '<label><input type=password id=a1></label>',
    'Try',
    '<label><input id=a1></label>',
    'Try'
  ],
  ['nothing typed yet, same id', '<p><input type=password id=a2></p>', '', '<p><input id=a2></p>', ''],
  [
    'nothing typed yet, same name elsewhere',
    '<p><input type=password name=a3></p>',
    '',
    '<div><b><input name=a3></b></div>',
    ''
  ],
  [
    'same purpose',
    '<p><input type=password autocomplete=new-password></p>',
    '',
    '<p><input autocomplete=new-password></p>',
    ''
  ],
  ['one character, no name at all', '<p><input type=password></p>', 'x', '<div><input></div>', 'x'],
  ['one character, another id', '<p><input type=password id=a4></p>', 'x', '<p><input id=a4-text></p>', 'x'],
  ['a textarea', '<p><input type=password name=a5></p>', 'ab', '<p><textarea name=a5></textarea></p>', 'ab']
]

const draw = (root: Element | ShadowRoot, html: string, shows: string) => {
  root.innerHTML = html
  const field = root.querySelector<HTMLInputElement>('input, textarea')!
  field.value = shows

  return field
}

const typeOn = (field: HTMLInputElement) => {
  field.dispatchEvent(new Event('beforeinput', { bubbles: true, composed: true }))
  field.value += 'Sample912'
}

test.each(swaps)('knows the field that takes over at the swap: %s', async (_name, was, typed, now, shows) => {
  for (const wait of [0, 16, 400]) {
    draw(document.body, was, typed)
    press(document.body)

    if (wait) {
      document.body.replaceChildren()
      await settled()
      vi.advanceTimersByTime(wait)
    }

    const shown = draw(document.body, now, shows)
    await settled()
    // Long after, and by then it says something else.
    vi.advanceTimersByTime(5000)
    typeOn(shown)

    expect(known(shown)).toBe(true)
    document.body.replaceChildren()
    await settled()
    vi.advanceTimersByTime(5000)
  }
})

test('knows it in a component, one that is itself drawn anew, and in a blank frame', async () => {
  const host = () => document.body.appendChild(document.createElement('x-form')).attachShadow({ mode: 'open' })
  const first = host()
  draw(first, '<p><input type=password id=b1></p>', 'Try')
  press(document.body)
  const inside = draw(first, '<p><input id=b1></p>', 'Try')
  await settled()
  typeOn(inside)
  expect(known(inside)).toBe(true)

  document.body.replaceChildren()
  const second = host()
  await settled()
  // A component library draws its contents a moment after it is in the page.
  const later = draw(second, '<p><input id=b1></p>', 'Try')
  await settled()
  typeOn(later)
  expect(known(later)).toBe(true)

  const frame = document.body.appendChild(document.createElement('iframe'))
  frame.dispatchEvent(new Event('load'))
  const page = frame.contentDocument!.body
  draw(page, '<p><input type=password id=b2></p>', 'Try')
  press(page)
  const framed = draw(page, '<p><input id=b2></p>', 'Try')
  await settled()
  typeOn(framed)
  expect(known(framed)).toBe(true)
})

test('knows password and repeat swapped together, through several toggles', async () => {
  const form = (type: string) =>
    `<div><input id=mail value=ab><input type=${type} name=c1><input type=${type} name=c2></div>`

  const inputs = () => [...document.querySelectorAll('input')]
  let values = ['', '']

  for (let n = 0; n < 6; n++) {
    document.body.innerHTML = form(n % 2 ? 'text' : 'password')
    inputs()
      .slice(1)
      .forEach((field, at) => (field.value = values[at]))
    await settled()

    if (n % 2) {
      expect(inputs().map(known)).toEqual([false, true, true])
    }

    press(document.body)
    values = values.map((value, at) => value + 'ab'[at])
    inputs()
      .slice(1)
      .forEach((field, at) => (field.value = values[at]))
  }
})

test.each([
  ['a search form', '<p><input id=d1 name=q value="reset steps"></p>'],
  ['a sign-up form', '<p><input id=d2 name=first><input id=d3 name=mail value=ada@example.com></p>'],
  ['a field without a name', '<p><input value="reset steps"></p>'],
  ['the same user name again, which is also the password', '<p><input id=user value=ada><input id=d4></p>'],
  ['a shared autocomplete=off', '<p><input id=d5 autocomplete=off value=1></p>']
])('leaves the fields readable when the sign-in form becomes %s', async (_name, now) => {
  document.body.innerHTML =
    '<p><input id=user value=ada><input type=password id=pass name=pass autocomplete=off value=ada></p>'
  press(document.body)
  document.body.innerHTML = now
  await settled()
  vi.advanceTimersByTime(5000)

  expect([...document.querySelectorAll('input')].map(known)).not.toContain(true)
})

/** A blank frame. jsdom gives one in a component no document, so there it shows
 *  that of another frame, which itself seems to have none. */
const blank = (parent: Element | ShadowRoot): HTMLIFrameElement => {
  const frame = parent.appendChild(document.createElement('iframe'))

  if (!frame.contentDocument) {
    const real = document.body.appendChild(document.createElement('iframe'))
    Object.defineProperty(frame, 'contentDocument', { value: real.contentDocument })
    Object.defineProperty(real, 'contentDocument', { value: null })
  }

  return frame
}

/** Components (s) and blank frames (f), one in the other. Returns where to draw. */
const nest = (steps: string) =>
  [...steps].reduce<Element | ShadowRoot>(
    (parent, step) =>
      step === 'f'
        ? blank(parent).contentDocument!.body
        : parent.appendChild(document.createElement('x-part')).attachShadow({ mode: 'open' }),
    document.body
  )

const heard: [how: string, by: () => void][] = [
  ['the page loaded', () => document.dispatchEvent(new Event('DOMContentLoaded', { bubbles: true }))],
  ['the focus went into a frame', () => window.dispatchEvent(new Event('blur'))],
  ['a field elsewhere got the focus', () => document.body.dispatchEvent(new Event('focusin', { bubbles: true }))],
  [
    'a key was pressed on a button',
    () => document.body.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, key: ' ' }))
  ],
  ['another field was asked about', () => known(document.body.appendChild(document.createElement('input')))]
]

describe.each(['s', 'f', 'sf', 'fs', 'sfsf'])('a box in %s (s: component, f: blank frame)', steps => {
  test.each(heard)('is known from when %s', async (_how, by) => {
    const box = add('<input type=password>', nest(steps))
    by()
    box.type = 'text'
    await settled()

    expect(known(box)).toBe(true)
  })

  test('is known once a frame around it has loaded, also when that was opened anew', async () => {
    const frame = blank(nest(steps))
    const doc = frame.contentDocument!
    press(document.body)
    doc.open()
    doc.write('<body><iframe></iframe></body>')
    doc.close()
    frame.dispatchEvent(new Event('load'))
    const box = add('<input type=password>', doc.querySelector('iframe')!.contentDocument!.body)
    box.type = 'text'
    await settled()

    expect(known(box)).toBe(true)
  })
})

test('knows the field that takes over in a page that nobody touched since it loaded', async () => {
  draw(document.body, '<p><input type=password id=e1></p>', 'Try')
  document.dispatchEvent(new Event('DOMContentLoaded', { bubbles: true }))
  const shown = draw(document.body, '<div><input id=e1></div>', 'Try')
  await settled()

  expect(known(shown)).toBe(true)
})

test('knows a copy elsewhere of a shown password that was typed on', async () => {
  const box = add('<input type=password id=pw><p><input id=copy></p>')
  fill(box, 'one')
  press(document.body)
  box.type = 'text'
  await settled()
  const copy = document.getElementById('copy') as HTMLInputElement
  box.value = copy.value = 'one and more'

  expect(known(copy)).toBe(true)
})

test('leaves an ordinary field with the same id in another component alone', () => {
  document.body.innerHTML = '<div id=one></div><div id=two></div>'
  const [one, two] = ['one', 'two'].map(id => document.getElementById(id)!.attachShadow({ mode: 'open' }))
  const other = add('<input id=field>', two)
  other.value = 'Berlin'
  fill(add('<input type=password id=field>', one))
  press(document.body)
  one.replaceChildren()

  expect(known(other)).toBe(false)
})
