// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { type AnnotateInPage, annotateInPageSource } from './in-page'

const SECRET = 'Made-Up-Secret-1'

/** Where the page draws `el`. jsdom has no layout of its own. */
const boxed = (el: Element, ...rects: [x: number, y: number, width: number, height: number][]) => {
  const list = rects.map(([x, y, width, height]) => ({
    bottom: y + height,
    height,
    left: x,
    right: x + width,
    top: y,
    width,
    x,
    y
  }))

  Object.defineProperty(el, '_rects', { configurable: true, value: list })
  el.getBoundingClientRect = () => list[0] as DOMRect
}

const realRects = Element.prototype.getClientRects

afterEach(() => {
  Element.prototype.getClientRects = realRects
  document.body.replaceChildren()
  document.querySelectorAll('hermes-annotate').forEach(node => node.remove())
})

const page = (html: string) => {
  Element.prototype.getClientRects = function (this: { _rects?: unknown }) {
    return (this._rects ?? []) as DOMRectList
  }

  document.body.innerHTML = html

  // As the guest gets it: stringified, with nothing but what it is handed.
  const api = new Function('return ' + annotateInPageSource())() as AnnotateInPage
  api.install()

  return api
}

const lids = () =>
  Array.from(document.querySelector('hermes-annotate')!.shadowRoot!.querySelectorAll('[data-annotate-covers] > div'))
    .filter(el => !el.hasAttribute('data-annotate-outline'))
    .map(el => {
      const { height, left, top, width } = (el as HTMLElement).style

      return [left, top, width, height].map(parseFloat)
    })

describe('what a picture of the page covers', () => {
  it('covers what the text redacts, neighbours of the pick included, and nothing else', async () => {
    const api = page(`
      <p id="plain">Plain</p><div id="marked" data-secret><b>${SECRET}</b></div>
      <input id="revealed" type="password" /><input id="dots" type="password" />
      <label for="revealed">Password <i id="copy">${SECRET}</i></label><input id="name" value="Ann" />`)
    const at = (id: string) => document.getElementById(id) as HTMLInputElement
    const ids = ['plain', 'marked', 'revealed', 'dots', 'copy', 'name']
    ids.forEach((id, i) => boxed(at(id), [10, i * 100 + 10, 100, 20]))
    at('revealed').value = at('dots').value = SECRET

    // Seen as a password box first, then shown as text by the page.
    await api.beginCapture()
    api.endCapture()
    at('revealed').type = 'text'

    expect(await api.beginCapture()).toBe(true)
    expect(lids()).toEqual([
      [8, 208, 104, 24],
      [8, 108, 104, 24],
      [8, 408, 104, 24]
    ])
    expect(api.endCapture()).toBe(true)
    expect(document.querySelector('hermes-annotate')!.shadowRoot!.querySelector('[data-annotate-covers]')).toBeNull()
  })

  it('covers inside components and frames, every line of an inline element, and only what a scroller lets through', async () => {
    const api = page('<x-card></x-card><iframe></iframe><div id="box" style="overflow:auto"><u data-secret>x</u></div>')
    const [card, frame, box] = Array.from(document.body.children) as [HTMLElement, HTMLIFrameElement, HTMLElement]
    const shadow = card.attachShadow({ mode: 'open' })
    shadow.innerHTML = '<span data-secret>x</span>'
    frame.contentDocument!.body.innerHTML = '<b data-secret>x</b>'
    boxed(shadow.firstElementChild!, [200, 10, 50, 20], [10, 30, 80, 20])
    boxed(frame, [100, 200, 300, 300])
    boxed(frame.contentDocument!.body.firstElementChild!, [5, 7, 50, 20])
    boxed(box, [400, 100, 100, 50])
    boxed(box.firstElementChild!, [400, 130, 100, 60])
    const inFrame = frame.contentWindow as unknown as { Element: typeof Element }
    inFrame.Element.prototype.getClientRects = Element.prototype.getClientRects

    expect(await api.beginCapture()).toBe(true)
    expect(lids()).toEqual([
      [198, 8, 54, 24],
      [8, 28, 84, 24],
      [103, 205, 54, 24],
      [398, 128, 104, 24]
    ])
    api.endCapture()
  })

  it.each([
    ['mirrored', 'scaleX(-1)', 'matrix(-1, 0, 0, 1, 0, 0)'],
    ['turned', 'rotate(90deg)', 'matrix(0, 1, -1, 0, 0, 0)']
  ])('covers all of a %s frame, untrimmed by what is in it', async (_name, _written, transform) => {
    const api = page(`<iframe style="transform:${transform}"></iframe>`)
    const frame = document.querySelector('iframe')!
    const inside = frame.contentDocument!
    inside.body.innerHTML = '<div style="overflow:auto"><b data-secret>x</b></div>'
    boxed(frame, [0, 0, 400, 100])
    boxed(inside.querySelector('div')!, [0, 0, 100, 100])
    boxed(inside.querySelector('b')!, [0, 10, 90, 20])
    const inFrame = frame.contentWindow as unknown as { Element: typeof Element }
    inFrame.Element.prototype.getClientRects = Element.prototype.getClientRects

    expect(await api.beginCapture()).toBe(true)
    expect(lids()).toEqual([[0, 0, 402, 102]])
    api.endCapture()
  })

  it('covers controls of any kind in a wrapper that calls itself a password box', async () => {
    const api = page('<div type="password"><button value="x">x</button></div><my-key type="password"></my-key>')
    const [wrapper, component] = Array.from(document.body.children)
    const shadow = component.attachShadow({ mode: 'open' })
    shadow.innerHTML = '<p><button value="x">x</button></p>'
    boxed(wrapper.firstElementChild!, [10, 10, 100, 20])
    boxed(shadow.querySelector('button')!, [10, 60, 100, 20])

    expect(await api.beginCapture()).toBe(true)
    expect(lids()).toEqual([
      [8, 8, 104, 24],
      [8, 58, 104, 24]
    ])
    api.endCapture()
  })

  it.each([
    ['an icon with a small margin', { content: '"*"', marginRight: '4px' }, true],
    ['one that is not drawn', { display: 'none', position: 'absolute' }, true],
    ['absolute', { position: 'absolute' }, false],
    ['relative and moved', { position: 'relative', top: '100px' }, false],
    ['transformed', { transform: 'matrix(1, 0, 0, 1, 0, 100)' }, false],
    ['translated', { translate: '0px 100px' }, false],
    ['on a path', { 'offset-path': 'path("M 0 0 L 9 9")' }, false],
    ['far off by its margin', { marginTop: '100px' }, false],
    ['pulled out by its margin', { marginLeft: '-60px' }, false],
    ['seen while its element is not', { visibility: 'visible' }, false]
  ])('text that a style sheet puts beside a secret: %s', async (name, written, taken) => {
    const api = page('<b data-secret>x</b>')
    const secret = document.querySelector('b')!
    boxed(secret, [10, 10, 100, 20])
    secret.style.visibility = name.startsWith('seen') ? 'hidden' : 'visible'
    const real = window.getComputedStyle.bind(window)

    const spy = vi.spyOn(window, 'getComputedStyle').mockImplementation((el, pseudo) => {
      if (!pseudo) {
        return real(el)
      }

      const { style } = document.createElement('i')
      const values: Record<string, string> = { content: '"secret"', visibility: 'inherit', ...written }

      return new Proxy(style, {
        get: (_target, key) =>
          key === 'getPropertyValue'
            ? (property: string) =>
                values[property] ??
                values[property.replace(/-(.)/g, (_all, letter: string) => letter.toUpperCase())] ??
                ''
            : (values[String(key)] ?? '')
      })
    })

    if (taken) {
      expect(await api.beginCapture()).toBe(true)
    } else {
      await expect(api.beginCapture()).rejects.toThrow('cannot tell where to cover')
    }

    spy.mockRestore()
    api.endCapture()
  })

  it('calls a picture off when what is covered moves, or more turns up, at any point', async () => {
    const api = page('<b data-secret>x</b><b id="later">x</b>')
    const secret = document.querySelector('b')!
    boxed(secret, [10, 10, 100, 20])
    boxed(document.getElementById('later')!, [10, 60, 100, 20])

    const ready = api.beginCapture()
    boxed(secret, [10, 40, 100, 20])
    expect(await ready).toBe(false)
    expect(api.endCapture()).toBe(false)

    expect(await api.beginCapture()).toBe(true)
    document.getElementById('later')!.setAttribute('data-secret', '')
    expect(api.endCapture()).toBe(false)
  })

  it('draws nothing on a page without anything secret', async () => {
    const api = page('<h1>Title</h1><input name="city" value="Rome" /><button>Go</button>')

    expect(await api.beginCapture()).toBe(true)
    expect(lids()).toEqual([])
    expect(api.endCapture()).toBe(true)
  })
})
