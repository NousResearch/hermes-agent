// Archive and pin ship unbound. A modified chord the user assigns must also fire
// from the composer, while the characters typed there stay text.
import { act, cleanup, renderHook } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

vi.mock('@/themes/context', () => ({
  useTheme: () => ({ resolvedMode: 'light', setMode: vi.fn() })
}))

beforeEach(() => {
  vi.resetModules()
  localStorage.clear()
  vi.spyOn(navigator, 'platform', 'get').mockReturnValue('Linux x86_64')
})

afterEach(async () => {
  cleanup()
  const { resetAllBindings } = await import('@/store/keybinds')
  resetAllBindings()
  vi.restoreAllMocks()
  window.document.body.replaceChildren()
})

async function mountWithBinding(actionId: string, combo: string) {
  const { useKeybinds } = await import('./use-keybinds')
  const { setBinding } = await import('@/store/keybinds')

  const deps = {
    archiveSelectedSession: vi.fn(),
    openNewSessionTab: vi.fn(),
    requestGateway: vi.fn(),
    startFreshSession: vi.fn(),
    toggleCommandCenter: vi.fn(),
    toggleSelectedPin: vi.fn()
  }

  renderHook(() => useKeybinds(deps), {
    wrapper: ({ children }: { children: ReactNode }) => <MemoryRouter>{children}</MemoryRouter>
  })
  act(() => setBinding(actionId, [combo]))

  const field = (root: string) => {
    const surface = window.document.createElement('div')
    surface.innerHTML = `<div data-slot="${root}"><div data-slot="composer-rich-input" contenteditable></div></div>`
    window.document.body.append(surface)
    const editor = surface.querySelector<HTMLElement>('[contenteditable]')!
    // jsdom does not implement isContentEditable.
    Object.defineProperty(editor, 'isContentEditable', { value: true })

    return editor
  }

  const input = field('composer-root')

  const press = (target: EventTarget, init: KeyboardEventInit) => {
    const event = new KeyboardEvent('keydown', { bubbles: true, cancelable: true, code: 'KeyA', ...init })
    act(() => {
      target.dispatchEvent(event)
    })

    return event
  }

  return { deps, field, input, press }
}

describe.each([
  ['session.archive', 'archiveSelectedSession', 'toggleSelectedPin'],
  ['session.togglePin', 'toggleSelectedPin', 'archiveSelectedSession']
] as const)('%s', (actionId, handler, otherHandler) => {
  it('runs an assigned Alt chord while the message box has focus', async () => {
    const { deps, input, press } = await mountWithBinding(actionId, 'alt+shift+a')
    const event = press(input, { altKey: true, key: 'A', shiftKey: true })

    expect(deps[handler]).toHaveBeenCalledOnce()
    expect(deps[otherHandler]).not.toHaveBeenCalled()
    expect(event.defaultPrevented).toBe(true)
  })

  it('leaves Alt editing keys to a terminal, a search field and the editor of an earlier message', async () => {
    const { deps, field, press } = await mountWithBinding(actionId, 'alt+d')
    const terminal = window.document.createElement('textarea')
    const search = window.document.createElement('input')
    window.document.body.append(terminal, search)

    for (const target of [terminal, search, field('aui_edit-composer-root')]) {
      expect(press(target, { altKey: true, code: 'KeyD', key: 'd' }).defaultPrevented).toBe(false)
    }

    expect(deps[handler]).not.toHaveBeenCalled()
  })

  it.each([
    ['a', { key: 'a' }],
    ['shift+a', { key: 'A', shiftKey: true }]
  ])('leaves %s to the focused text field', async (combo, init) => {
    const { deps, input, press } = await mountWithBinding(actionId, combo)

    expect(press(input, init).defaultPrevented).toBe(false)
    expect(deps[handler]).not.toHaveBeenCalled()

    // The binding itself is live: only the text field holds it back.
    press(window.document.body, init)
    expect(deps[handler]).toHaveBeenCalledOnce()
  })

  it('leaves an AltGr character on the same keys to the text field', async () => {
    const { deps, input, press } = await mountWithBinding(actionId, 'alt+shift+a')
    const event = press(input, { altKey: true, key: 'Ą', modifierAltGraph: true, shiftKey: true })

    expect(event.getModifierState('AltGraph')).toBe(true)
    expect(event.defaultPrevented).toBe(false)
    expect(deps[handler]).not.toHaveBeenCalled()
  })

  it('leaves an Option character to the text field on macOS, where ⌘ chords still run', async () => {
    vi.spyOn(navigator, 'platform', 'get').mockReturnValue('MacIntel')
    const option = await mountWithBinding(actionId, 'alt+shift+a')

    expect(option.press(option.input, { altKey: true, key: 'Å', shiftKey: true }).defaultPrevented).toBe(false)
    expect(option.deps[handler]).not.toHaveBeenCalled()

    const { setBinding } = await import('@/store/keybinds')
    act(() => setBinding(actionId, ['mod+shift+a']))
    option.press(option.input, { key: 'a', metaKey: true, shiftKey: true })
    expect(option.deps[handler]).toHaveBeenCalledOnce()
  })
})
