// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { annotateInPage, type AnnotateInPage, annotateInPageSource, type AnnotatePinChrome } from './in-page'

afterEach(() => {
  document.body.replaceChildren()
  document.querySelectorAll('hermes-annotate').forEach(node => node.remove())
})

describe('annotateInPage overlay', () => {
  it('installs a host and tears it down completely', () => {
    const api = annotateInPage(document)
    api.install()

    expect(api.isInstalled()).toBe(true)
    expect(document.querySelector('hermes-annotate')).toBeTruthy()

    api.teardown()

    expect(api.isInstalled()).toBe(false)
    expect(document.querySelector('hermes-annotate')).toBeNull()
  })

  it('numbers the markers for stacked pins', () => {
    const api = annotateInPage(document)
    api.install()
    api.showPins([
      { kind: 'element', number: 1, rect: { height: 24, width: 80, x: 10, y: 10 } },
      { kind: 'area', number: 2, rect: { height: 40, width: 120, x: 20, y: 80 } }
    ])

    expect(api.getMarkerNumbers()).toEqual([1, 2])
  })

  it('keeps a pin glued to its element after the element moves', () => {
    const word = document.createElement('span')
    word.id = 'target-word'
    word.textContent = 'hello'
    document.body.appendChild(word)
    let top = 40
    word.getBoundingClientRect = () => ({
      bottom: top + 20,
      height: 20,
      left: 10,
      right: 90,
      toJSON: () => ({}),
      top,
      width: 80,
      x: 10,
      y: top
    })

    const api = annotateInPage(document)
    api.install()
    api.showPins([
      { kind: 'element', number: 1, rect: { height: 20, width: 80, x: 10, y: 40 }, selector: '#target-word' }
    ])

    const pin = () =>
      document.querySelector('hermes-annotate')!.shadowRoot!.querySelector('[data-annotate-pin="1"]') as HTMLElement

    expect(pin().style.top).toBe('40px')
    top = 200
    api.relocate()
    expect(pin().style.top).toBe('200px')
    api.teardown()
  })

  it('keeps the picked element when the draft becomes a pin, even if the selector is wrong', () => {
    const word = document.createElement('span')
    word.id = 'target-word'
    word.textContent = 'hello'
    document.body.appendChild(word)
    let top = 40
    word.getBoundingClientRect = () => ({
      bottom: top + 20,
      height: 20,
      left: 10,
      right: 90,
      toJSON: () => ({}),
      top,
      width: 80,
      x: 10,
      y: top
    })
    document.elementFromPoint = () => word

    const api = annotateInPage(document)
    api.install()
    const host = document.querySelector('hermes-annotate') as HTMLElement
    host.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0, clientX: 20, clientY: 48 }))
    host.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, button: 0, clientX: 21, clientY: 49 }))

    api.showPins([
      { kind: 'element', number: 1, rect: { height: 20, width: 80, x: 10, y: 40 }, selector: '#does-not-exist' }
    ])

    const pin = () =>
      document.querySelector('hermes-annotate')!.shadowRoot!.querySelector('[data-annotate-pin="1"]') as HTMLElement

    expect(pin().style.top).toBe('40px')
    top = 180
    api.relocate()
    expect(pin().style.top).toBe('180px')
    api.teardown()
  })

  it('emits pick-element with compact identity on click', async () => {
    const button = document.createElement('button')
    button.id = 'go'
    button.textContent = 'Go'
    document.body.appendChild(button)
    button.getBoundingClientRect = () => ({
      bottom: 34,
      height: 24,
      left: 10,
      right: 90,
      toJSON: () => ({}),
      top: 10,
      width: 80,
      x: 10,
      y: 10
    })
    document.elementFromPoint = () => button

    const api = annotateInPage(document)
    api.install()
    const pending = api.wait()
    const host = document.querySelector('hermes-annotate') as HTMLElement

    host.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0, clientX: 20, clientY: 20 }))
    host.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, button: 0, clientX: 21, clientY: 21 }))

    const event = await pending

    expect(event.type).toBe('pick-element')

    if (event.type === 'pick-element') {
      expect(event.identity.tag).toBe('button')
      expect(event.identity.selector).toContain('go')
      expect(event.identity.text).toBe('Go')
      expect(event.identity.html).toContain('<button')
      expect(event.identity.html).toContain('Go')
    }
  })

  it('redacts secret-shaped values before the markup leaves the page', async () => {
    const form = document.createElement('form')
    form.setAttribute('data-api-key', 'sk-live-1234567890')
    form.innerHTML =
      '<input type="password" value="hunter2"><input type="hidden" name="csrf" value="tok_abc">' +
      '<input type="email" value="me@example.com">'
    document.body.appendChild(form)
    form.getBoundingClientRect = () => ({
      bottom: 60,
      height: 50,
      left: 0,
      right: 200,
      toJSON: () => ({}),
      top: 10,
      width: 200,
      x: 0,
      y: 10
    })
    document.elementFromPoint = () => form

    const api = annotateInPage(document)
    api.install()
    const pending = api.wait()
    const host = document.querySelector('hermes-annotate') as HTMLElement

    host.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0, clientX: 20, clientY: 20 }))
    host.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, button: 0, clientX: 21, clientY: 21 }))

    const event = await pending

    expect(event.type).toBe('pick-element')

    if (event.type === 'pick-element') {
      expect(event.identity.html).not.toContain('hunter2')
      expect(event.identity.html).not.toContain('tok_abc')
      expect(event.identity.html).not.toContain('sk-live-1234567890')
      expect(event.identity.html).toContain('[redacted]')
      // A non-secret field keeps its value — redaction is targeted, not a blanket wipe.
      expect(event.identity.html).toContain('me@example.com')
    }

    api.teardown()
  })

  it('redacts secret attributes on descendants, not only on the picked node', async () => {
    const section = document.createElement('section')
    const child = document.createElement('button')
    child.setAttribute('data-api-key', 'sk-live-nested')
    child.textContent = 'Pay'
    section.appendChild(child)
    document.body.appendChild(section)
    section.getBoundingClientRect = () => ({
      bottom: 60,
      height: 50,
      left: 0,
      right: 200,
      toJSON: () => ({}),
      top: 10,
      width: 200,
      x: 0,
      y: 10
    })
    document.elementFromPoint = () => section

    const api = annotateInPage(document)
    api.install()
    const pending = api.wait()
    const host = document.querySelector('hermes-annotate') as HTMLElement

    host.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0, clientX: 20, clientY: 20 }))
    host.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, button: 0, clientX: 21, clientY: 21 }))

    const event = await pending

    expect(event.type).toBe('pick-element')

    if (event.type === 'pick-element') {
      expect(event.identity.html).not.toContain('sk-live-nested')
      expect(event.identity.html).toContain('[redacted]')
      expect(event.identity.html).toContain('Pay')
    }

    api.teardown()
  })

  it('redacts a typed password that never became a value attribute', async () => {
    const wrap = document.createElement('div')
    const input = document.createElement('input')
    input.type = 'password'
    input.value = 'typed-secret-999'
    wrap.appendChild(input)
    document.body.appendChild(wrap)
    wrap.getBoundingClientRect = () => ({
      bottom: 60,
      height: 50,
      left: 0,
      right: 200,
      toJSON: () => ({}),
      top: 10,
      width: 200,
      x: 0,
      y: 10
    })
    document.elementFromPoint = () => wrap

    const api = annotateInPage(document)
    api.install()
    const pending = api.wait()
    const host = document.querySelector('hermes-annotate') as HTMLElement

    host.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0, clientX: 20, clientY: 20 }))
    host.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, button: 0, clientX: 21, clientY: 21 }))

    const event = await pending

    expect(event.type).toBe('pick-element')

    if (event.type === 'pick-element') {
      expect(event.identity.html).not.toContain('typed-secret-999')
      expect(event.identity.html).toContain('[redacted]')
    }

    api.teardown()
  })

  // The guest page gets the overlay as source, with the secret-control rule it
  // shares with the act engine shipped alongside it.
  it('redacts a typed password when injected as source', async () => {
    const wrap = document.createElement('div')
    const input = document.createElement('input')
    input.type = 'password'
    input.value = 'typed-secret-999'
    wrap.appendChild(input)
    document.body.appendChild(wrap)
    wrap.getBoundingClientRect = () => ({
      bottom: 60,
      height: 50,
      left: 0,
      right: 200,
      toJSON: () => ({}),
      top: 10,
      width: 200,
      x: 0,
      y: 10
    })
    document.elementFromPoint = () => wrap

    const api = new Function('return ' + annotateInPageSource())() as AnnotateInPage
    api.install()
    const pending = api.wait()
    const host = document.querySelector('hermes-annotate') as HTMLElement

    host.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0, clientX: 20, clientY: 20 }))
    host.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, button: 0, clientX: 21, clientY: 21 }))

    const event = await pending

    expect(event.type).toBe('pick-element')

    if (event.type === 'pick-element') {
      expect(event.identity.html).not.toContain('typed-secret-999')
      expect(event.identity.html).toContain('[redacted]')
    }

    api.teardown()
  })

  it('redacts a secret textarea body and does not leak it as Target text', async () => {
    const form = document.createElement('form')
    const area = document.createElement('textarea')
    area.name = 'id_token'
    area.value = 'BEGIN PRIVATE KEY'
    form.appendChild(area)
    document.body.appendChild(form)
    form.getBoundingClientRect = () => ({
      bottom: 60,
      height: 50,
      left: 0,
      right: 200,
      toJSON: () => ({}),
      top: 10,
      width: 200,
      x: 0,
      y: 10
    })
    document.elementFromPoint = () => form

    const api = annotateInPage(document)
    api.install()
    const pending = api.wait()
    const host = document.querySelector('hermes-annotate') as HTMLElement

    host.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0, clientX: 20, clientY: 20 }))
    host.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, button: 0, clientX: 21, clientY: 21 }))

    const event = await pending

    expect(event.type).toBe('pick-element')

    if (event.type === 'pick-element') {
      expect(event.identity.html).not.toContain('BEGIN PRIVATE KEY')
      expect(event.identity.text).not.toContain('BEGIN PRIVATE KEY')
      expect(event.identity.html).toContain('[redacted]')
    }

    api.teardown()
  })

  it('budgets the markup so one comment cannot paste a whole section', async () => {
    const section = document.createElement('section')
    section.innerHTML = '<p>filler filler filler</p>'.repeat(200)
    document.body.appendChild(section)
    section.getBoundingClientRect = () => ({
      bottom: 400,
      height: 400,
      left: 0,
      right: 300,
      toJSON: () => ({}),
      top: 0,
      width: 300,
      x: 0,
      y: 0
    })
    document.elementFromPoint = () => section

    const api = annotateInPage(document)
    api.install()
    const pending = api.wait()
    const host = document.querySelector('hermes-annotate') as HTMLElement

    host.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0, clientX: 20, clientY: 20 }))
    host.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, button: 0, clientX: 21, clientY: 21 }))

    const event = await pending

    if (event.type === 'pick-element') {
      expect(event.identity.html.length).toBeLessThanOrEqual(600)
      expect(event.identity.html.startsWith('<section>')).toBe(true)
    }

    api.teardown()
  })

  it('shows the draft marker before a capture can photograph it', async () => {
    const api = annotateInPage(document)
    api.install()
    api.showDraft({ height: 24, width: 80, x: 10, y: 10 }, 2)

    const ready = await api.beginCapture()
    const shadow = document.querySelector('hermes-annotate')!.shadowRoot!
    const draft = shadow.querySelector('[data-annotate-outline="draft"]') as HTMLElement
    const marker = draft.querySelector('[data-annotate-marker]')

    expect(ready).toBe(true)
    expect(draft.style.display).toBe('block')
    expect(marker?.getAttribute('data-annotate-marker')).toBe('2')
    api.teardown()
  })

  it('hides saved pins during a capture so a neighbour marker cannot land in the crop', async () => {
    const api = annotateInPage(document)
    api.install()
    api.showPins([
      { kind: 'element', number: 1, rect: { height: 24, width: 80, x: 10, y: 10 } },
      { kind: 'element', number: 2, rect: { height: 24, width: 80, x: 10, y: 40 } }
    ])
    api.showDraft({ height: 24, width: 80, x: 10, y: 70 }, 3)

    const shadow = document.querySelector('hermes-annotate')!.shadowRoot!
    const pins = () => shadow.querySelector('[data-annotate-pin="1"]')!.parentElement as HTMLElement

    expect(pins().style.display).not.toBe('none')

    await api.beginCapture()

    expect(pins().style.display).toBe('none')
    // The draft's own marker must survive — it is the point of the crop.
    expect((shadow.querySelector('[data-annotate-outline="draft"]') as HTMLElement).style.display).toBe('block')

    api.endCapture()

    expect(pins().style.display).toBe('block')
    api.teardown()
  })

  it("keeps the agent's pointer and labels out of the picture", async () => {
    const marks = document.createElement('hermes-watch')
    document.body.appendChild(marks)
    const api = annotateInPage(document)
    api.install()
    api.showDraft({ height: 24, width: 80, x: 10, y: 10 }, 1)

    await api.beginCapture()
    expect(marks.style.display).toBe('none')
    api.endCapture()
    expect(marks.style.display).toBe('block')

    marks.remove()
    api.teardown()
  })

  it('draws where the element is on a page that zooms itself', () => {
    Object.defineProperty(document.documentElement, 'currentCSSZoom', { configurable: true, value: 0.8 })
    const api = annotateInPage(document)
    api.install()
    const host = document.querySelector('hermes-annotate') as HTMLElement

    expect(host.style.getPropertyValue('zoom')).toBe('1.25')
    Reflect.deleteProperty(document.documentElement, 'currentCSSZoom')
    api.relocate()
    expect(host.style.getPropertyValue('zoom')).toBe('1')
    api.teardown()
  })

  it('opens a saved comment from its mark, and gives its element to no other comment', async () => {
    const [first, last] = ['first', 'last'].map(id => {
      const el = document.createElement('p')
      el.id = id
      document.body.appendChild(el)

      return el
    })

    const pin = (number: number, selector: string) =>
      ({ kind: 'element', number, rect: { height: 20, width: 80, x: 10, y: number * 40 }, selector }) as const

    const api = annotateInPage(document)
    api.install()
    api.showPins([pin(1, '#first'), pin(3, '#last')])
    const shadow = document.querySelector('hermes-annotate')!.shadowRoot!
    const mark = shadow.querySelector('[data-annotate-pin="1"] button') as HTMLElement
    const down = new MouseEvent('mousedown', { bubbles: true, button: 0, cancelable: true, composed: true })
    mark.focus()
    mark.dispatchEvent(down)
    mark.click()

    // The press is the mark's own: it starts no new comment under it.
    expect(down.defaultPrevented).toBe(false)
    expect(await api.wait()).toMatchObject({ number: 1, type: 'open-pin' })

    api.showDraft({ height: 20, width: 80, x: 10, y: 40 }, 1)
    api.showPins([pin(1, '#first'), pin(3, '#last')])
    expect(shadow.activeElement?.textContent).toBe('1')
    first.remove()
    api.relocate()
    expect((shadow.querySelector('[data-annotate-pin="3"]') as HTMLElement).style.display).toBe('block')
    expect(api.getMarkerNumbers()).toEqual([1, 3])
    last.remove()
    api.teardown()
  })

  it('finds the element of two comments on it again after a reload', () => {
    const word = document.createElement('p')
    word.id = 'both'
    document.body.appendChild(word)
    const api = annotateInPage(document)
    api.install()
    api.showPins(
      [1, 2].map(number => ({ kind: 'element', number, rect: { height: 1, width: 1, x: 1, y: 1 }, selector: '#both' }))
    )

    const marks = document
      .querySelector('hermes-annotate')!
      .shadowRoot!.querySelectorAll<HTMLElement>('[data-annotate-pin]')
    expect([...marks].map(mark => mark.style.display)).toEqual(['block', 'block'])
    word.remove()
    api.teardown()
  })

  it('refuses to dress a capture when the overlay is gone', async () => {
    const api = annotateInPage(document)

    expect(await api.beginCapture()).toBe(false)
  })

  it('owns wheel scrolling instead of also allowing the native wheel action', () => {
    const scroller = document.createElement('div')
    scroller.style.overflowY = 'auto'
    Object.defineProperties(scroller, {
      clientHeight: { configurable: true, value: 100 },
      scrollHeight: { configurable: true, value: 500 }
    })
    document.body.appendChild(scroller)
    document.elementFromPoint = () => scroller

    const api = annotateInPage(document)
    api.install()
    const host = document.querySelector('hermes-annotate') as HTMLElement
    const wheel = new WheelEvent('wheel', { bubbles: true, cancelable: true, deltaY: 30 })

    host.dispatchEvent(wheel)

    expect(wheel.defaultPrevented).toBe(true)
    expect(scroller.scrollTop).toBe(30)
    api.teardown()
  })
})

describe('annotate on every kind of page', () => {
  /** What the pointer is over, per document or component, as the browser answers. */
  const over = (root: Document | ShadowRoot, el: Element) => {
    root.elementFromPoint = () => el
  }

  const boxed = (el: Element, x: number, y: number, width = 80, height = 20) => {
    const at = { x, y }
    el.getBoundingClientRect = () =>
      ({
        bottom: at.y + height,
        height,
        left: at.x,
        right: at.x + width,
        top: at.y,
        width,
        x: at.x,
        y: at.y
      }) as DOMRect

    return at
  }

  const start = () => {
    const api = new Function('return ' + annotateInPageSource())() as AnnotateInPage
    api.install()

    return api
  }

  const press = async (api: AnnotateInPage, from = [20, 20], to = from) => {
    const pending = api.wait()
    const host = document.querySelector('hermes-annotate') as HTMLElement
    host.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, clientX: from[0], clientY: from[1] }))
    host.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, clientX: to[0], clientY: to[1] }))

    return pending
  }

  const mark = (number: number) => {
    const pin = document
      .querySelector('hermes-annotate')!
      .shadowRoot!.querySelector(`[data-annotate-pin="${number}"]`) as HTMLElement

    return pin.style.display === 'none' ? 'hidden' : pin.style.top
  }

  // Electron awaits only the browser's own promises. zone.js replaces the global
  // one, and Annotate then took the promise's innards for a pick (#137992).
  it('answers with a real promise on a page that replaced Promise', () => {
    const real = globalThis.Promise
    const api = start()
    class ZoneAwarePromise {
      then() {}
    }

    try {
      globalThis.Promise = ZoneAwarePromise as unknown as PromiseConstructor
      expect(api.wait()).toBeInstanceOf(real)
    } finally {
      globalThis.Promise = real
      api.teardown()
    }
  })

  it('picks the element inside a component and a same-site frame, where it is on the page', async () => {
    document.body.innerHTML = '<x-card></x-card><iframe></iframe>'
    const [card, frame] = Array.from(document.body.children) as [HTMLElement, HTMLIFrameElement]
    const shadow = card.attachShadow({ mode: 'open' })
    shadow.innerHTML = '<b class="buy">Buy</b>'
    frame.contentDocument!.body.innerHTML = '<i class="sell">Sell</i>'
    boxed(frame, 100, 200, 300, 300)
    boxed(shadow.firstElementChild!, 10, 30)
    boxed(frame.contentDocument!.body.firstElementChild!, 5, 7)
    over(shadow, shadow.firstElementChild!)
    over(frame.contentDocument!, frame.contentDocument!.body.firstElementChild!)
    const api = start()

    over(document, card)
    const inCard = await press(api)
    over(document, frame)
    const inFrame = await press(api, [110, 210])
    api.teardown()

    expect(inCard).toMatchObject({
      identity: { inside: 'body>x-card', selector: 'b.buy', text: 'Buy' },
      rect: { x: 10, y: 30 }
    })
    expect(inFrame).toMatchObject({ identity: { inside: 'body>iframe', text: 'Sell' }, rect: { x: 105, y: 207 } })
  })

  it('finds the same row again after a stop and a start, and tells the agent that row', async () => {
    const row = '<section><div><div><div><div><div><span class="t">Row</span></div></div></div></div></div></section>'
    document.body.innerHTML = row.repeat(3)
    const rows = Array.from(document.querySelectorAll('.t'))
    rows.forEach((el, i) => boxed(el, 0, i * 100))
    over(document, rows[2])
    const first = start()
    const picked = await press(first)
    const identity = picked.type === 'pick-element' ? picked.identity : undefined
    const pin = {
      kind: 'element' as const,
      number: 1,
      rect: { height: 20, width: 80, x: 0, y: 200 },
      selector: identity?.selector
    }

    first.showPins([pin])
    first.teardown()
    const second = start()
    second.showPins([pin])

    expect(mark(1)).toBe('200px')
    expect(document.querySelectorAll(identity!.selector)).toHaveLength(1)
    second.showPins([])
    second.teardown()
  })

  it('finds an element again in its own component, not in an equal one beside it', async () => {
    window.document.body.innerHTML = '<x-card></x-card><x-card></x-card><x-card></x-card>'

    const texts = Array.from(window.document.querySelectorAll('x-card')).map((card, i) => {
      const shadow = card.attachShadow({ mode: 'open' })
      shadow.innerHTML = '<div><b>Same</b></div>'
      boxed(shadow.querySelector('b')!, 0, i * 100)
      over(shadow, shadow.querySelector('b')!)

      return shadow.querySelector('b')!
    })

    over(
      window.document,
      texts[1].getRootNode() instanceof ShadowRoot ? (texts[1].getRootNode() as ShadowRoot).host : texts[1]
    )
    const api = start()
    const picked = await press(api)
    const identity = picked.type === 'pick-element' ? picked.identity : undefined

    // A session that knows nothing of the last one, as after a reload.
    api.showPins([])
    const rect = { height: 20, width: 80, x: 0, y: 900 }
    const page = { ...rect }
    api.showPins([{ inside: identity?.inside, kind: 'element', number: 1, page, rect, selector: identity?.selector }])

    expect(mark(1)).toBe('100px')
    api.showPins([])
    api.teardown()
  })

  it('keeps the comment being written when the marks of another page are drawn', async () => {
    window.document.body.innerHTML = '<b>One</b><i>Two</i>'
    const [one, two] = Array.from(window.document.body.children)
    boxed(one, 0, 100)
    boxed(two, 0, 300)
    over(window.document, one)
    const api = start()
    await press(api)

    const rect = { height: 20, width: 80, x: 0, y: 300 }
    api.showPins([{ kind: 'element', number: 1, rect, selector: 'i' }], true)
    expect(mark(1)).toBe('300px')

    // Its own element is still the one the comment is about.
    api.showPins([{ kind: 'element', number: 2, rect: { ...rect, y: 100 } }])
    expect(mark(2)).toBe('100px')
    api.showPins([])
    api.teardown()
  })

  const pick = (event: Awaited<ReturnType<AnnotateInPage['wait']>>, number: number): AnnotatePinChrome => {
    if (event.type === 'pick-element') {
      const { inside, selector, text } = event.identity

      return { inside, kind: 'element', number, rect: event.rect, selector, text }
    }

    if (event.type !== 'pick-area') {
      throw new Error(event.type)
    }

    return { ...event.anchor, kind: 'area', number, page: event.page, rect: event.rect }
  }

  const again = (api: AnnotateInPage, pins: AnnotatePinChrome[]) => {
    api.teardown()
    const next = start()
    next.showPins(pins)

    return next
  }

  it.each([
    [
      'two areas on the background',
      [
        [10, 20],
        [60, 50]
      ],
      [
        [310, 210],
        [350, 240]
      ],
      ['20px', '210px']
    ],
    [
      'an area, then a button',
      [
        [10, 20],
        [60, 50]
      ],
      [
        [300, 200],
        [300, 200]
      ],
      ['20px', '200px']
    ],
    [
      'a button, then an area',
      [
        [300, 200],
        [300, 200]
      ],
      [
        [10, 20],
        [60, 50]
      ],
      ['200px', '20px']
    ]
  ])('keeps each mark in its place when the next is saved: %s', async (_name, first, second, places) => {
    window.document.body.innerHTML = '<button>Buy</button>'
    const button = window.document.querySelector('button')!
    boxed(button, 300, 200)
    window.document.elementFromPoint = (x, y) => (x === 300 && y === 200 ? button : window.document.body)
    let api = start()
    const pins = [pick(await press(api, first[0], first[1]), 1)]
    api.showPins(pins)
    pins.push(pick(await press(api, second[0], second[1]), 2))
    api.showPins(pins)
    expect([mark(1), mark(2)]).toEqual(places)

    api = again(api, pins)
    expect([mark(1), mark(2)]).toEqual(places)
    api.showPins([])
    api.teardown()
  })

  it('does not take the next sibling for an element that is gone, marked itself or not', async () => {
    window.document.body.innerHTML = '<p>One</p><p>Two</p><p>Two</p>'
    const rows = Array.from(window.document.querySelectorAll('p'))
    rows.forEach((row, i) => boxed(row, 0, i * 100))
    let api = start()
    const pins: AnnotatePinChrome[] = []

    for (const i of [0, 1]) {
      over(window.document, rows[i])
      pins.push(pick(await press(api), i + 1))
      api.showPins(pins)
    }

    rows[0].remove()
    api.relocate()
    expect([mark(1), mark(2)]).toEqual(['hidden', '100px'])

    // The third says the same as the second, and is not its new copy either.
    rows[1].remove()
    api.relocate()
    expect([mark(1), mark(2)]).toEqual(['hidden', 'hidden'])
    api = again(api, pins)
    expect([mark(1), mark(2)]).toEqual(['hidden', 'hidden'])
    api.showPins([])
    api.teardown()
  })

  it.each([false, true])(
    'keeps an area, and follows the new copy of what it is on (comment mode stopped: %s)',
    async stopped => {
      window.document.body.innerHTML = '<div><button>Buy</button></div>'
      const button = window.document.querySelector('button')!
      const at = boxed(button, 0, 100)
      over(window.document, button)
      let api = start()
      const pins = [pick(await press(api, [10, 105], [60, 115]), 1)]
      api.showPins(pins)

      if (stopped) {
        api.teardown()
      }

      button.remove()

      if (!stopped) {
        api.relocate()
        expect(mark(1)).toBe('105px')
      }

      const copy = button.cloneNode(true) as Element
      at.y = 0
      boxed(copy, 0, 300)
      window.document.querySelector('div')!.append(copy)
      api = again(api, pins)
      expect(mark(1)).toBe('305px')
      api.showPins([])
      api.teardown()
    }
  )

  it('leaves no words of a comment with the page, and nothing at all once the comments are gone', async () => {
    window.document.body.innerHTML = '<p id="salary">Secret plan</p>'
    boxed(window.document.querySelector('p')!, 0, 100, 200, 60)
    over(window.document, window.document.querySelector('p')!)
    const left = () => Object.entries(window).filter(([name]) => /^__hermesAnnotate(Pins|Births)$/.test(name))
    let api = start()
    const pins = [pick(await press(api), 1)]
    api.showPins(pins)
    pins.push(pick(await press(api, [10, 110], [60, 140]), 2))
    api.showPins(pins)
    expect(pins[1]).toMatchObject({ off: { x: 10, y: 10 }, selector: '#salary', text: 'Secret plan' })
    expect(left()).toHaveLength(2)
    const words = (value: unknown) => JSON.stringify(value, (key, held) => (key === 'el' ? undefined : held))
    expect(words(left())).not.toMatch(/salary|Secret/)

    // Another page of the same document, and back.
    api.showPins([], false, true)
    expect(words(left())).not.toMatch(/salary|Secret/)
    api = again(api, pins)
    expect([mark(1), mark(2)]).toEqual(['100px', '110px'])
    api.showPins([])
    api.teardown()
    expect(left()).toEqual([])
  })

  it('takes a mirrored frame itself for the target, not a guess at what is in it', async () => {
    window.document.body.innerHTML = '<iframe style="transform: matrix(-1, 0, 0, 1, 0, 0)"></iframe>'
    const frame = window.document.querySelector('iframe')!
    frame.contentDocument!.body.innerHTML = '<i>Sell</i>'
    boxed(frame, 100, 200, 300, 300)
    boxed(frame.contentDocument!.body.firstElementChild!, 5, 7)
    over(window.document, frame)
    over(frame.contentDocument!, frame.contentDocument!.body.firstElementChild!)
    const api = start()

    expect(await press(api, [110, 210])).toMatchObject({ identity: { tag: 'iframe' } })
    api.teardown()
  })

  it.each([false, true])(
    'follows an area in a scrolled box after another page and back (drawn anew: %s)',
    async anew => {
      window.document.body.innerHTML = '<div style="overflow:auto"><p>Text</p></div>'
      boxed(window.document.querySelector('div')!, 0, 0, 300, 400)
      let text = window.document.querySelector('p')!
      let at = boxed(text, 0, 100, 200, 60)
      over(window.document, text)
      const api = start()
      const pin = pick(await press(api, [10, 110], [60, 140]), 1)
      // Saved with the page already elsewhere.
      api.showPins([], false, true)
      expect(
        window.document.querySelector('hermes-annotate')!.shadowRoot!.querySelector('[data-annotate-pin]')
      ).toBeNull()

      if (anew) {
        const copy = text.cloneNode(true) as HTMLParagraphElement
        at = boxed(copy, 0, 100, 200, 60)
        text.replaceWith(copy)
        text = copy
      }

      api.showPins([pin])
      at.y = 40
      api.relocate()
      expect(mark(1)).toBe('50px')
      api.showPins([])
      api.teardown()
    }
  )

  it('looks for the elements of several missing marks in one walk, and not on every frame', async () => {
    window.document.body.innerHTML = '<b>1</b><b>2</b><b>3</b>'
    const rows = Array.from(window.document.querySelectorAll('b'))
    const api = start()
    const pins: AnnotatePinChrome[] = []

    for (const row of rows) {
      boxed(row, 0, 50)
      over(window.document, row)
      pins.push(pick(await press(api), pins.length + 1))
      api.showPins(pins)
    }

    rows.forEach(row => row.remove())
    const walks = vi.spyOn(window.document, 'querySelectorAll')

    for (let frame = 0; frame < 15; frame++) {
      api.relocate()
    }

    expect(walks.mock.calls.filter(([selector]) => selector === '*')).toHaveLength(1)
    walks.mockRestore()
    api.showPins([])
    api.teardown()
  })

  it('moves a dragged area with the box it is in, and hides it once scrolled out', async () => {
    document.body.innerHTML = '<div style="overflow:auto"><p>Text</p></div>'
    const text = document.querySelector('p')!
    boxed(document.querySelector('div')!, 0, 0, 300, 200)
    const at = boxed(text, 0, 100, 200, 60)
    over(document, text)
    const api = start()
    const picked = await press(api, [10, 110], [60, 140])

    api.showPins([{ kind: 'area', number: 1, rect: picked.type === 'pick-area' ? picked.rect : ({} as DOMRect) }])
    expect(mark(1)).toBe('110px')
    at.y = 40
    api.relocate()
    expect(mark(1)).toBe('50px')
    at.y = -90
    api.relocate()
    expect(mark(1)).toBe('hidden')
    api.showPins([])
    api.teardown()
  })

  it('takes an area whose drag ends on the scrollbar, and cuts it at the edge of the page', async () => {
    const api = start()
    const host = window.document.querySelector('hermes-annotate') as HTMLElement
    over(window.document, window.document.body)

    for (const [x, y] of [
      [window.innerWidth - 5, 330],
      [window.innerWidth + 300, -40]
    ]) {
      const pending = api.wait()
      host.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, clientX: 60, clientY: 60 }))
      // The browser gives what is not over the overlay to the page itself.
      const to = { bubbles: true, clientX: x, clientY: y }
      window.document.documentElement.dispatchEvent(new MouseEvent('mousemove', to))
      window.document.documentElement.dispatchEvent(new MouseEvent('mouseup', to))

      const right = Math.min(x, window.innerWidth)
      expect(await pending).toMatchObject({
        rect: { height: Math.abs(Math.max(0, y) - 60), width: right - 60, x: 60, y: Math.min(60, Math.max(0, y)) },
        type: 'pick-area'
      })
    }

    api.teardown()
  })

  it('says so when the page will not tell where the element is', async () => {
    document.body.innerHTML = '<b>Here</b>'
    document.body.firstElementChild!.getBoundingClientRect = () => ({}) as DOMRect
    over(document, document.body.firstElementChild!)
    const api = start()

    expect(await press(api)).toEqual({ type: 'lost' })
    api.teardown()
  })
})

describe('annotate secret fields', () => {
  /** Pick `target` through the overlay as the guest page gets it: injected as
   *  source, with the shared secret rule shipped alongside. */
  async function pick(target: Element) {
    ;(target as HTMLElement).getBoundingClientRect = () =>
      ({ bottom: 60, height: 50, left: 0, right: 200, top: 10, width: 200, x: 0, y: 10 }) as DOMRect
    document.elementFromPoint = () => target

    const api = new Function('return ' + annotateInPageSource())() as AnnotateInPage
    api.install()
    const pending = api.wait()
    const host = document.querySelector('hermes-annotate') as HTMLElement

    host.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0, clientX: 20, clientY: 20 }))
    host.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, button: 0, clientX: 21, clientY: 21 }))

    const event = await pending
    api.teardown()

    return JSON.stringify(event.type === 'pick-element' ? event.identity : null)
  }

  const wrapped = (html: string) => {
    const wrap = document.createElement('div')
    wrap.innerHTML = html
    document.body.appendChild(wrap)

    return wrap
  }

  it('redacts a data-secret native control', async () => {
    const wrap = wrapped(
      '<input data-secret value="Made-Up-Secret-1" /><textarea data-secret>Made-Up-Secret-2</textarea>'
    )

    expect(await pick(wrap)).not.toMatch(/Made-Up-Secret/)
  })

  it('redacts what is picked inside something marked secret', async () => {
    const wrap = wrapped(
      '<div data-secret><b title="Made-Up-Secret-1">Made-Up-Secret-2</b></div><x-key data-secret></x-key>'
    )
    const shadow = wrap.lastElementChild!.attachShadow({ mode: 'open' })
    shadow.innerHTML = '<i>Made-Up-Secret-3</i>'

    for (const part of [wrap.querySelector('b')!, shadow.firstElementChild!]) {
      expect(await pick(part)).not.toMatch(/Made-Up-Secret/)
    }
  })

  it('drops the options of a secret select', async () => {
    const wrap = wrapped(
      '<select name="session_token"><option value="Made-Up-Secret-1">Made-Up-Secret-2</option></select>'
    )

    expect(await pick(wrap)).not.toMatch(/Made-Up-Secret/)
  })

  it('redacts metadata that repeats what a password box holds', async () => {
    const wrap = wrapped('<input type="password" placeholder="Password" />')
    const box = wrap.querySelector('input')!
    box.value = 'Made-Up-Secret-123'

    for (const attr of ['aria-label', 'title', 'data-mirror']) {
      box.setAttribute(attr, box.value)
    }

    const picked = await pick(wrap)

    expect(picked).not.toMatch(/Made-Up-Secret/)
    expect(picked).toContain('Password')
  })

  // The same ties the act engine follows: what a password field holds must not
  // leave the page through its label, hint, output or legend either.
  const tied = (html: string, value = 'Made-Up-Secret-123') => {
    const wrap = wrapped(html.replace('@', value))
    ;(wrap.querySelector('#pw') as HTMLInputElement).value = value

    return wrap.querySelector('#target')!
  }

  it.each([
    ['label[for]', '<label id="target" for="pw">@</label><input id="pw" type="password" />'],
    ['a wrapping label', '<label id="target">@ <input /><input id="pw" type="password" /></label>'],
    [
      'an aria-labelledby source',
      '<b id="target" title="@">@</b><input id="pw" type="password" aria-labelledby="no target" />'
    ],
    [
      'an aria-describedby hint',
      '<p id="target">Mad<i>e-Up-Secret</i>-123</p><input id="pw" type="password" aria-describedby="target" />'
    ],
    [
      'a child of a hint',
      '<p id="hint"><a id="target">@</a></p><input id="pw" type="password" aria-describedby="hint" />'
    ],
    [
      'a wrapper around a hint',
      '<div id="target"><span id="hint">@</span></div><input id="pw" type="password" aria-describedby="hint" />'
    ],
    ['output[for]', '<input id="pw" type="password" /><output id="target" for="no pw">@</output>'],
    ['a legend', '<fieldset><legend><b id="target">@</b></legend><input id="pw" type="password" /></fieldset>']
  ])('redacts a copy of a password field in %s', async (_kind, html) => {
    expect(await pick(tied(html))).not.toMatch(/Made-Up-Secret|e-Up-Secret/)
  })

  it('redacts only the part of a pick that repeats a tied password field', async () => {
    const target = tied(
      '<form id="target" style="padding:1px"><label for="pw">Password 1</label><input id="pw" type="password" />' +
        '<p id="hint" class="h1">Yours: <b>@</b></p><button data-step="1">Step 1</button></form>',
      '1'
    )
    target.querySelector('#pw')!.setAttribute('aria-describedby', 'hint')

    const picked = JSON.parse(await pick(target)) as { html: string; text: string }

    expect(picked.html).toBe(
      '<form id="target" style="padding:1px"><label for="pw">[redacted]</label><input id="pw" type="password" ' +
        'aria-describedby="hint" value="[redacted]"><p id="hint" class="[redacted]">Yours: <b>[redacted]</b></p>' +
        '<button data-step="1">Step 1</button></form>'
    )
    expect(picked.text).toBe('[redacted]Yours: [redacted]Step 1')
  })

  it('keeps text and attributes that a hidden field happens to repeat', async () => {
    const wrap = wrapped(
      '<form id="target" style="padding:16px"><input type="hidden" name="step" value="1" /><button>Step 1: Continue</button></form>'
    )
    const picked = JSON.parse(await pick(wrap.firstElementChild!)) as { html: string; text: string }

    expect(picked.html).toBe(
      '<form id="target" style="padding:16px"><input type="hidden" name="step" value="[redacted]"><button>Step 1: Continue</button></form>'
    )
    expect(picked.text).toBe('Step 1: Continue')
  })

  it('picks an element whose id is not a valid selector', async () => {
    const target = tied('<button id="target">Save changes</button><input id="pw" type="password" />')
    target.id = 'target\nnext "x"] [y'
    document.getElementById('pw')!.setAttribute('aria-describedby', target.id)

    expect(JSON.parse(await pick(target)).text).toBe('Save changes')
  })

  it('keeps a password box redacted after a show-password toggle', async () => {
    // The page prefilled one secret; the user typed another over it.
    const wrap = wrapped('<input type="password" value="Made-Up-Secret-1" />')
    const box = wrap.querySelector('input')!
    box.value = 'Made-Up-Secret-2'

    await pick(wrap)
    box.type = 'text'

    expect(await pick(wrap)).not.toMatch(/Made-Up-Secret/)
  })
})
