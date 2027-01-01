// @vitest-environment jsdom
import { beforeEach, expect, it, vi } from 'vitest'

import { type PageTextPart, pageTextSource } from './page-text'

// The way the guest runs it: as source, with no module scope.
const read = () => new Function('return ' + pageTextSource())() as PageTextPart[]

const said = () =>
  read()
    .filter(part => typeof part === 'string')
    .join('\n')

function frameIn(parent: Element, html: string) {
  const frame = parent.appendChild(document.createElement('iframe'))
  const realm = frame.contentWindow as unknown as { Element: typeof Element }

  realm.Element.prototype.getBoundingClientRect = Element.prototype.getBoundingClientRect
  frame.contentDocument!.body.innerHTML = html

  return frame
}

beforeEach(() => {
  vi.spyOn(Element.prototype, 'getBoundingClientRect').mockReturnValue({ height: 40, width: 40 } as DOMRect)
  document.body.innerHTML = '<h1>Parent heading</h1><div id="slot"></div>'
})

it('includes open shadow roots and nested same-origin frames', () => {
  const slot = document.getElementById('slot')!
  const host = slot.appendChild(document.createElement('shop-form'))

  host.attachShadow({ mode: 'open' }).innerHTML = '<p>Return your order</p>'
  frameIn(frameIn(slot, '<p>Lesson one</p>').contentDocument!.body, '<p>Pick an answer</p>')

  expect(said()).toMatch(/Parent heading[^]*Return your order[^]*Lesson one[^]*Pick an answer/)
})

it('leaves out protected text in the page, a shadow root and a frame, and keeps what is around it', () => {
  const slot = document.getElementById('slot')!
  const guarded = '<p>Your code: <b data-secret>s3cret</b> expires soon</p>'
  const mirrored = '<label for="pw">Now hunter2</label><input id="pw" type="password" value="hunter2">'

  slot.innerHTML = guarded + '<div id="more"></div><shop-form></shop-form>'
  slot.querySelector('shop-form')!.attachShadow({ mode: 'open' }).innerHTML = guarded + mirrored
  frameIn(document.getElementById('more')!, guarded + mirrored)

  expect(said()).not.toMatch(/s3cret|hunter2/)
  expect(said().match(/Your code:\s+expires soon/g)).toHaveLength(3)
})

it('leaves out what a textarea says elsewhere when the preload knows it took over from a password box', () => {
  document.getElementById('slot')!.innerHTML =
    '<label for="pw">Now hunter2</label><textarea id="pw">hunter2</textarea><output for="pw">hunter2</output><p>Around it</p>'
  const answer = (event: Event) => event.preventDefault()
  window.addEventListener('hermes-was-password', answer, true)

  try {
    expect(said()).not.toContain('hunter2')
    expect(said()).toContain('Around it')
  } finally {
    window.removeEventListener('hermes-was-password', answer, true)
  }
})

it('asks the frames around a field before the field, so that the preload can listen there', () => {
  const slot = document.getElementById('slot')!
  const frame = frameIn(slot, '<label for="pw">Now hunter2</label><input id="pw" value="hunter2">')
  const yes = (event: Event) => event.preventDefault()

  const listen = (event: Event) =>
    event.composedPath()[0] === frame && frame.contentWindow!.addEventListener('hermes-was-password', yes, true)

  window.addEventListener('hermes-was-password', listen, true)

  try {
    expect(said()).not.toContain('hunter2')
  } finally {
    window.removeEventListener('hermes-was-password', listen, true)
  }
})

it('hands back the way to a frame of another site and skips one that is not on show', () => {
  document.getElementById('slot')!.innerHTML =
    '<iframe src="https://ads.example/" style="display: none"></iframe><iframe src="https://pay.example/f?token=abc"></iframe>'

  document.querySelectorAll('iframe').forEach((frame, at) => {
    Object.defineProperty(frame, 'contentDocument', { value: null })
    // A browser numbers a window's frames; jsdom does not.
    Object.defineProperty(window, at, { configurable: true, value: frame.contentWindow })
  })

  expect(read().slice(1)).toEqual([{ site: 'https://pay.example', steps: [{ at: 1, of: 2 }] }])
})
