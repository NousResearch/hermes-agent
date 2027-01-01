import { cleanup, fireEvent, renderHook } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { $appQuestion } from '@/store/app-question'
import { $bindings, $capture, beginCapture, endCapture } from '@/store/keybinds'

import { useKeybinds } from './use-keybinds'

vi.mock('@/themes/context', () => ({ useTheme: () => ({ resolvedMode: 'light', setMode: vi.fn() }) }))

afterEach(() => {
  cleanup()
  $appQuestion.set(null)
  endCapture()
})

it('records no Tab as a shortcut while it moves between the answers to the quit question', () => {
  renderHook(
    () =>
      useKeybinds({
        archiveSelectedSession: vi.fn(),
        openNewSessionTab: vi.fn(),
        requestGateway: vi.fn(),
        startFreshSession: vi.fn(),
        toggleCommandCenter: vi.fn(),
        toggleSelectedPin: vi.fn()
      }),
    { wrapper: ({ children }: { children: ReactNode }) => <MemoryRouter>{children}</MemoryRouter> }
  )

  const before = $bindings.get()
  beginCapture('composer.cancel')
  $appQuestion.set({ id: 1, keep: () => undefined })
  expect(fireEvent.keyDown(window, { code: 'Tab', key: 'Tab' })).toBe(true)
  expect($bindings.get()).toBe(before)
  expect($capture.get()).not.toBeNull()

  $appQuestion.set(null)
  expect(fireEvent.keyDown(window, { code: 'Tab', key: 'Tab' })).toBe(false)
})
