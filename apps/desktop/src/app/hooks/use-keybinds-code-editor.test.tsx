import { act, cleanup, render, screen } from '@testing-library/react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { useKeybinds } from './use-keybinds'

vi.mock('@/themes/context', () => ({
  useTheme: () => ({ resolvedMode: 'light', setMode: vi.fn() })
}))

function App() {
  const { pathname } = useLocation()
  useKeybinds({
    archiveSelectedSession: vi.fn(),
    openNewSessionTab: vi.fn(),
    requestGateway: vi.fn(),
    startFreshSession: vi.fn(),
    toggleCommandCenter: vi.fn(),
    toggleSelectedPin: vi.fn()
  })

  return (
    <>
      <output>{pathname}</output>
      <div className="cm-editor">
        <div contentEditable data-testid="editor" suppressContentEditableWarning />
      </div>
      <textarea aria-label="composer" />
    </>
  )
}

function press(target: Element, init: KeyboardEventInit) {
  act(() => {
    target.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, cancelable: true, ctrlKey: true, ...init }))
  })
}

afterEach(cleanup)

it('leaves Ctrl+/ to a focused file editor and keeps it opening the shortcuts page elsewhere', () => {
  render(<App />, { wrapper: ({ children }) => <MemoryRouter>{children}</MemoryRouter> })
  const path = () => screen.getByRole('status').textContent

  press(screen.getByTestId('editor'), { code: 'Slash', key: '/' })
  expect(path()).toBe('/')

  press(screen.getByRole('textbox', { name: 'composer' }), { code: 'Slash', key: '/' })
  expect(path()).toBe('/settings')
})

it('reads the chord by the slash it types, not by the physical key', async () => {
  const { codeEditorClaimsCombo, comboFromEvent, typedCombo } = await import('@/lib/keybinds/combo')
  render(<App />, { wrapper: ({ children }) => <MemoryRouter>{children}</MemoryRouter> })
  const editor = screen.getByTestId('editor')

  const claims = (init: KeyboardEventInit) => {
    const event = new KeyboardEvent('keydown', { ctrlKey: true, shiftKey: true, ...init })

    return codeEditorClaimsCombo(editor, typedCombo(event, comboFromEvent(event) ?? ''))
  }

  // Czech types "/" with Shift+ú, whose physical chord switches to the previous agent.
  expect(claims({ code: 'BracketLeft', key: '/' })).toBe(true)
  // The same physical chord on a US keyboard stays the app's.
  expect(claims({ code: 'BracketLeft', key: '{' })).toBe(false)
})
