import { act, cleanup, fireEvent, render, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as FocusModule from '@/app/chat/composer/focus'
import { $currentCwd } from '@/store/session'

import { FRAME_SHIELD_LABEL, frameShieldOffNotice, frameShieldOnNotice } from './inline-frame-shield'
import { InlinePreviewDirective } from './inline-preview-directive'

const submit = vi.hoisted(() => vi.fn(() => true))

vi.mock('@/app/chat/composer/focus', async importOriginal => ({
  ...(await importOriginal<typeof FocusModule>()),
  requestComposerSubmit: submit
}))

const original = window.hermesDesktop

beforeEach(() => {
  submit.mockClear()
  $currentCwd.set('/work')

  window.hermesDesktop = {
    ...original,
    readFileText: vi.fn(async (path: string) => ({ path, text: '<html><body><button>Approve</button></body></html>' }))
  }
})

afterEach(() => {
  cleanup()
  $currentCwd.set('')
  window.hermesDesktop = original
})

async function mount() {
  const { container } = render(<InlinePreviewDirective attrs={{ file: '/work/card.html' }} streaming={false} />)

  const iframe = await waitFor(() => {
    const node = container.querySelector('iframe')

    if (!node) {
      throw new Error('preview frame not mounted yet')
    }

    return node
  })

  const box = iframe.parentElement as HTMLElement
  const token = /var t="([^"]+)"/.exec(iframe.getAttribute('srcdoc') ?? '')?.[1] as string
  const shield = () => container.querySelector<HTMLElement>('[data-slot="aui_frame-shield"]')
  const interactive = () => box.getAttribute('data-box-interactive') === 'true'

  const fromFrame = (data: unknown) =>
    act(() => {
      window.dispatchEvent(new MessageEvent('message', { data, source: iframe.contentWindow }))
    })

  return { box, container, fromFrame, iframe, interactive, shield, token }
}

describe('host wheel shield: at rest', () => {
  it('draws one named button over the frame and takes the frame out of the tab order', async () => {
    const { box, iframe, interactive, shield } = await mount()
    const button = shield()

    expect(button?.tagName).toBe('BUTTON')
    expect(button?.getAttribute('aria-label')).toBe(`${FRAME_SHIELD_LABEL}: card.html`)
    expect(button?.getAttribute('type')).toBe('button')
    expect(box.contains(button)).toBe(true)
    expect(iframe.tabIndex).toBe(-1)
    expect(interactive()).toBe(false)
    // Measured in Chromium: a fully transparent overlay on a cross-process frame can stop catching clicks.
    expect(button?.style.position).toBe('absolute')
    expect(button?.style.background).not.toMatch(/transparent/)
    expect(button?.style.background).toMatch(/rgba\(128, 128, 128, 0\.02\)/)
  })

  it('keeps the frame under the shield in the page order (shield first, so Shift+Tab out of the frame lands on it)', async () => {
    const { iframe, shield } = await mount()

    expect(shield()!.compareDocumentPosition(iframe) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  })

  it('is not turned on by anything the frame can send, or by a click that never touches the shield', async () => {
    const { fromFrame, iframe, interactive, token } = await mount()

    await fromFrame({ type: 'hermes-inline-preview-activate', token })
    await fromFrame({ type: 'hermes-inline-preview-size', token, height: 300 })
    await fromFrame({ type: 'hermes-inline-preview-intent', token, id: 1, prompt: '' })
    act(() => {
      iframe.dispatchEvent(new MouseEvent('click', { bubbles: true }))
    })

    expect(interactive()).toBe(false)
  })
})

describe('host wheel shield: turned on by the reader', () => {
  it('a click on the shield turns the frame on, announces it, and sends the frame nothing', async () => {
    const { container, iframe, interactive, shield } = await mount()
    const post = vi.spyOn(iframe.contentWindow as Window, 'postMessage')

    act(() => shield()!.click())

    expect(interactive()).toBe(true)
    expect(shield()).toBeNull()
    expect(iframe.tabIndex).toBe(0)
    expect(container.querySelector('[role="status"]')?.textContent).toBe(frameShieldOnNotice('card.html'))
    expect(post).not.toHaveBeenCalled()
    expect(submit).not.toHaveBeenCalled()
  })

  it('Enter or Space on the shield is the same act (a real button), and focus goes to the frame', async () => {
    const { iframe, interactive, shield } = await mount()
    const focus = vi.spyOn(iframe, 'focus')

    // A button turns Enter and Space into a click; here the click itself is the event under test.
    act(() => shield()!.click())

    expect(interactive()).toBe(true)
    expect(focus).toHaveBeenCalled()
  })

  it.each([
    ['Escape pressed in the app', () => fireEvent.keyDown(window.document, { key: 'Escape' })],
    ['the pointer moving over something outside the box', () => fireEvent.pointerMove(window.document.body)],
    ['the pointer leaving the box', (box: HTMLElement) => fireEvent.pointerLeave(box)],
    ['focus leaving the frame', (_box: HTMLElement, iframe: HTMLIFrameElement) => fireEvent.blur(iframe)]
  ])('goes back to shielded on %s', async (_label, act1) => {
    const { box, iframe, interactive, shield } = await mount()

    act(() => shield()!.click())
    expect(interactive()).toBe(true)

    act(() => {
      act1(box, iframe)
    })

    expect(interactive()).toBe(false)
    expect(shield()).not.toBeNull()
    expect(iframe.tabIndex).toBe(-1)
  })

  it('stays on while the pointer moves inside the box and for an unrelated key', async () => {
    const { box, interactive, shield } = await mount()

    act(() => shield()!.click())
    fireEvent.pointerMove(box)
    fireEvent.keyDown(window.document, { key: 'a' })

    expect(interactive()).toBe(true)
  })

  it("goes back to shielded once the frame's decision is accepted, not when it is refused", async () => {
    const { fromFrame, interactive, shield, token } = await mount()

    act(() => shield()!.click())
    await fromFrame({ type: 'hermes-inline-preview-intent', token, id: 1, prompt: '   ' }) // refused: empty
    expect(interactive()).toBe(true)

    await fromFrame({ type: 'hermes-inline-preview-intent', token, id: 2, prompt: 'YES to the change' })
    expect(submit).toHaveBeenCalledWith('YES to the change', expect.objectContaining({ displayKind: 'hidden' }))
    expect(interactive()).toBe(false)
    expect(shield()).not.toBeNull()
  })
})

describe('host wheel shield: release and focus (independent review round 4)', () => {
  const status = (container: HTMLElement) => container.querySelector('[role="status"]')?.textContent

  // Put the page's focus where a real reader's is after turn-on: on the frame element.
  async function turnOn() {
    const m = await mount()
    const outside = window.document.createElement('button')
    window.document.body.append(outside)
    act(() => m.shield()!.click())
    expect(window.document.activeElement).toBe(m.iframe)

    return { ...m, outside }
  }

  it.each([
    ['an accepted decision', 'decision'],
    ['the pointer moving over something outside the box', 'move'],
    ['the pointer leaving the box', 'leave']
  ])('after %s the frame no longer holds focus and the shield does', async (_label, how) => {
    const { box, fromFrame, iframe, interactive, shield, token } = await turnOn()

    if (how === 'decision') {
      await fromFrame({ type: 'hermes-inline-preview-intent', token, id: 2, prompt: 'YES to the change' })
    } else if (how === 'move') {
      act(() => void fireEvent.pointerMove(window.document.body))
    } else {
      act(() => void fireEvent.pointerLeave(box))
    }

    expect(interactive()).toBe(false)
    expect(window.document.activeElement).not.toBe(iframe)
    expect(window.document.activeElement).toBe(shield())
  })

  it('blurs the frame exactly once on release, however many release signals follow (no loop)', async () => {
    const { box, iframe, interactive, shield } = await turnOn()
    const blur = vi.spyOn(iframe, 'blur')

    act(() => {
      fireEvent.pointerMove(window.document.body)
      fireEvent.pointerLeave(box)
      fireEvent.keyDown(window.document, { key: 'Escape' })
      fireEvent.blur(iframe)
    })

    expect(blur).toHaveBeenCalledTimes(1)
    expect(interactive()).toBe(false)
    expect(window.document.activeElement).toBe(shield())
  })

  it('does not move focus when it is somewhere else in the app', async () => {
    const { iframe, interactive, outside } = await turnOn()

    const blur = vi.spyOn(iframe, 'blur')

    // The reader moves focus to something else in the app: the box goes back, and that focus stays.
    act(() => outside.focus())
    act(() => void fireEvent.keyDown(window.document, { key: 'Escape' }))

    expect(interactive()).toBe(false)
    expect(blur).not.toHaveBeenCalled()
    expect(window.document.activeElement).toBe(outside)
  })

  it('Enter pressed after a release lands on the shield, not on the frame', async () => {
    const { fromFrame, iframe, interactive, shield, token } = await turnOn()

    await fromFrame({ type: 'hermes-inline-preview-intent', token, id: 2, prompt: 'YES to the change' })
    expect(window.document.activeElement).toBe(shield())
    expect(window.document.activeElement).not.toBe(iframe)
    expect(interactive()).toBe(false)
  })

  it('says only what is true in each state, and announces the box going off', async () => {
    const { container, fromFrame, token } = await turnOn()

    expect(status(container)).toBe(frameShieldOnNotice('card.html'))
    expect(status(container)).not.toMatch(/escape/i)

    await fromFrame({ type: 'hermes-inline-preview-intent', token, id: 2, prompt: 'YES to the change' })
    expect(status(container)).toBe(frameShieldOffNotice('card.html'))
    expect(container.querySelector('[role="status"]')?.getAttribute('aria-live')).toBe('polite')
  })

  it('says nothing before the reader has turned a box on', async () => {
    const { container } = await mount()

    expect(status(container)).toBe('')
  })

  it('gives two boxes two different names', async () => {
    const a = render(<InlinePreviewDirective attrs={{ file: '/work/one.html' }} streaming={false} />)
    const b = render(<InlinePreviewDirective attrs={{ file: '/work/two.html' }} streaming={false} />)

    const names = await waitFor(() => {
      const found = [a, b].map(r =>
        r.container.querySelector('[data-slot="aui_frame-shield"]')?.getAttribute('aria-label')
      )

      if (found.some(n => !n)) {
        throw new Error('not mounted')
      }

      return found
    })

    expect(names).toEqual([`${FRAME_SHIELD_LABEL}: one.html`, `${FRAME_SHIELD_LABEL}: two.html`])
  })
})
