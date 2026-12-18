// @vitest-environment jsdom
import { afterEach, describe, expect, it } from 'vitest'

import { annotateInPage, type AnnotateInPage } from './in-page'

afterEach(() => {
  document.body.replaceChildren()
  document.querySelectorAll('hermes-annotate').forEach(node => node.remove())
})

function rectOf(el: Element) {
  el.getBoundingClientRect = () => ({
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
}

function pick(api: AnnotateInPage, el: Element) {
  document.elementFromPoint = () => el
  const host = document.querySelector('hermes-annotate') as HTMLElement
  host.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0, clientX: 20, clientY: 20 }))
  host.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, button: 0, clientX: 20, clientY: 20 }))
  void api
}

function heading(text = 'Pricing'): HTMLElement {
  const el = document.createElement('h2')
  el.id = 'title'
  el.textContent = text
  el.style.setProperty('color', 'rgb(10, 20, 30)')
  rectOf(el)
  document.body.appendChild(el)

  return el
}

describe('annotate adjust (preview-only style and text overrides)', () => {
  it('tries a new font size, then cancel restores the original inline style exactly', () => {
    const el = heading()
    const api = annotateInPage(document)
    api.install()
    pick(api, el)

    const result = api.adjust({ styles: { color: 'rgb(200, 0, 0)', 'font-size': '30px' } })

    expect(result.ok).toBe(true)
    expect(el.style.getPropertyValue('font-size')).toBe('30px')

    if (result.ok) {
      expect(result.before.styles.color).toBe('rgb(10, 20, 30)')
      expect(result.after.styles['font-size']).toBe('30px')
    }

    api.hideDraft()

    expect(el.style.getPropertyValue('font-size')).toBe('')
    expect(el.style.getPropertyValue('color')).toBe('rgb(10, 20, 30)')
    api.teardown()
  })

  it('flags a stale target after a rerender and never touches the replacement element', () => {
    const el = heading()
    const api = annotateInPage(document)
    api.install()
    pick(api, el)

    expect(api.adjust({ styles: { 'font-size': '22px' } }).ok).toBe(true)

    // The framework rerenders: same id, same selector, new node.
    const fresh = document.createElement('h2')
    fresh.id = 'title'
    fresh.textContent = 'Pricing'
    el.replaceWith(fresh)

    const second = api.adjust({ styles: { 'font-size': '40px' } })

    expect(second).toEqual({ ok: false, reason: 'stale' })
    expect(fresh.getAttribute('style')).toBeNull()
    api.teardown()
  })

  it('refuses properties outside the allowlist and values that could load anything', () => {
    const el = heading()
    const api = annotateInPage(document)
    api.install()
    pick(api, el)

    expect(api.adjust({ styles: { position: 'fixed' } })).toEqual({
      ok: false,
      property: 'position',
      reason: 'rejected'
    })
    expect(api.adjust({ styles: { color: 'url(https://example.test/x)' } })).toEqual({
      ok: false,
      property: 'color',
      reason: 'rejected'
    })
    expect(el.style.getPropertyValue('position')).toBe('')
    api.teardown()
  })

  it('edits plain text only on a text-only element and reverts it', () => {
    const el = heading('Choose a plan')
    const api = annotateInPage(document)
    api.install()
    pick(api, el)

    const result = api.adjust({ styles: {}, text: 'Pick your plan' })

    expect(result.ok).toBe(true)
    expect(el.textContent).toBe('Pick your plan')

    if (result.ok) {
      expect(result.before.text).toBe('Choose a plan')
      expect(result.after.text).toBe('Pick your plan')
    }

    api.hideDraft()
    expect(el.textContent).toBe('Choose a plan')

    const parent = document.createElement('div')
    parent.innerHTML = '<span>a</span><span>b</span>'
    rectOf(parent)
    document.body.appendChild(parent)
    pick(api, parent)

    expect(api.adjust({ styles: {}, text: 'flat' })).toEqual({ ok: false, property: 'text', reason: 'rejected' })
    expect(parent.children.length).toBe(2)
    api.teardown()
  })

  it('keeps a saved adjustment on screen until its pin goes away, then restores the page', () => {
    const el = heading()
    const api = annotateInPage(document)
    api.install()
    pick(api, el)
    api.adjust({ styles: { 'letter-spacing': '2px' } })
    api.commitAdjust(1)
    api.showPins([{ kind: 'element', number: 1, rect: { height: 24, width: 80, x: 10, y: 10 }, selector: '#title' }])
    api.hideDraft()

    expect(el.style.getPropertyValue('letter-spacing')).toBe('2px')

    api.showPins([])

    expect(el.style.getPropertyValue('letter-spacing')).toBe('')
    api.teardown()
  })

  it('restores the exact original longhands and baseline after two saved tries on one element', () => {
    const el = heading()
    el.style.setProperty('padding-top', '8px')
    el.style.setProperty('font-size', '12px')
    const api = annotateInPage(document)
    api.install()
    pick(api, el)
    api.adjust({ styles: { color: 'rgb(200, 0, 0)' } })
    api.hideDraft()

    expect(el.style.getPropertyValue('padding-top')).toBe('8px')

    pick(api, el)
    api.adjust({ styles: { 'font-size': '30px' } })
    api.commitAdjust(1)
    pick(api, el)
    const second = api.adjust({ styles: { 'font-size': '40px' } })
    api.commitAdjust(2)
    api.showPins([])

    expect(second.ok && Object.keys(second.after.styles)).toEqual(['font-size'])
    expect(el.style.getPropertyValue('font-size')).toBe('12px')
    expect(el.style.getPropertyPriority('font-size')).toBe('')
    expect(el.style.getPropertyValue('padding-top')).toBe('8px')
    api.teardown()
  })

  it('describes a second comment on an adjusted element from the page, not the first try', async () => {
    const el = heading()
    el.style.setProperty('font-size', '28px')
    const api = annotateInPage(document)
    api.install()
    pick(api, el)
    api.adjust({ styles: { 'font-size': '36px' }, text: 'Plans' })
    api.commitAdjust(1)
    api.showPins([{ kind: 'element', number: 1, rect: { height: 24, width: 80, x: 10, y: 10 }, selector: '#title' }])
    api.hideDraft()
    await api.wait()
    pick(api, el)

    const second = await api.wait()
    const original = api.readAdjust()
    const tried = api.adjust({ styles: { color: 'rgb(0, 0, 200)' } })
    const identity = second.type === 'pick-element' ? second.identity : null

    expect(identity?.html).toContain('font-size: 28px')
    expect(identity?.html).not.toContain('important')
    expect(identity?.css['font-size']).toBe('28px')
    expect(identity?.text).toBe('Pricing')
    expect(original?.styles['font-size']).toBe('28px')
    expect(original?.text).toBe('Pricing')
    expect(tried.ok && tried.before.styles['font-size']).toBe('28px')
    // The first saved try stays on screen.
    expect(el.style.getPropertyValue('font-size')).toBe('36px')
    expect(el.style.getPropertyPriority('font-size')).toBe('important')
    expect(el.textContent).toBe('Plans')
    api.teardown()
    expect(el.textContent).toBe('Pricing')
    expect(el.style.getPropertyValue('font-size')).toBe('28px')
    expect(el.style.getPropertyPriority('font-size')).toBe('')
  })

  it('drops a late write for an older pick instead of applying it to the newly picked element', () => {
    const first = heading('Plans')
    const second = heading('Pricing')
    second.id = 'pricing'
    const api = annotateInPage(document)
    api.install()
    pick(api, first)
    const original = api.readAdjust()
    // The user picks another element before the first draft's try reaches the page.
    pick(api, second)

    expect(api.adjust({ pick: original?.pick, styles: { 'font-size': '40px' } }).ok).toBe(false)
    expect(second.getAttribute('style')).toBe('color: rgb(10, 20, 30);')
    expect(first.getAttribute('style')).toBe('color: rgb(10, 20, 30);')
    // The new pick's own writes still land.
    expect(api.adjust({ pick: api.readAdjust()?.pick, styles: { 'font-size': '18px' } }).ok).toBe(true)
    expect(second.style.getPropertyValue('font-size')).toBe('18px')
    api.teardown()
  })

  it('leaves text the page rewrote after a try alone on cancel', () => {
    const el = heading('Pricing')
    const api = annotateInPage(document)
    api.install()
    pick(api, el)
    api.adjust({ styles: {}, text: 'Plans' })
    el.textContent = 'Live price'
    api.hideDraft()

    expect(el.textContent).toBe('Live price')
    api.teardown()
  })

  it('teardown restores every adjusted element', () => {
    const el = heading()
    const api = annotateInPage(document)
    api.install()
    pick(api, el)
    api.adjust({ styles: { padding: '12px' } })

    api.teardown()

    expect(el.style.getPropertyValue('padding')).toBe('')
  })
})
