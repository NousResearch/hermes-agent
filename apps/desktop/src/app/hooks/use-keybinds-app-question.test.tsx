import { act, cleanup, fireEvent, renderHook } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { $isAppQuestionOpen } from '@/store/app-question'
import { $commandPaletteOpen, closeCommandPalette } from '@/store/command-palette'

import { useKeybinds } from './use-keybinds'

vi.mock('@/themes/context', () => ({ useTheme: () => ({ resolvedMode: 'light', setMode: vi.fn() }) }))

afterEach(() => {
  cleanup()
  $isAppQuestionOpen.set(false)
  closeCommandPalette()
})

it('runs no shortcut behind the question whether to quit', () => {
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

  const pressPalette = () => act(() => void fireEvent.keyDown(window, { code: 'KeyK', ctrlKey: true, key: 'k' }))

  $isAppQuestionOpen.set(true)
  pressPalette()
  expect($commandPaletteOpen.get()).toBe(false)

  $isAppQuestionOpen.set(false)
  pressPalette()
  expect($commandPaletteOpen.get()).toBe(true)
})
