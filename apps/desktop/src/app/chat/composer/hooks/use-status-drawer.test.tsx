import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $widthClass } from '@/app/redesign/breakpoints'
import { $collapsedStatusDrawers } from '@/store/composer-status-drawer'
import type * as SessionStates from '@/store/session-states'

import { useStatusDrawer } from './use-status-drawer'

vi.mock('@/store/session-states', async importOriginal => ({
  ...(await importOriginal<typeof SessionStates>()),
  knownOwnerForSession: () => ({ connectionId: 'local', profile: 'default', targetProfile: 'default' })
}))

beforeEach(() => {
  $collapsedStatusDrawers.set([])
  $widthClass.set('wide')
})

afterEach(() => {
  $widthClass.set('wide')
})

it('keeps stored conversations independent from drafts and other conversations', () => {
  const { result, rerender } = renderHook(({ sessionKey }) => useStatusDrawer(sessionKey), {
    initialProps: { sessionKey: null as string | null }
  })

  act(() => result.current.toggle())
  expect(result.current.collapsed).toBe(true)

  rerender({ sessionKey: 'existing-a' })
  expect(result.current.collapsed).toBe(false)
  act(() => result.current.toggle())
  rerender({ sessionKey: 'existing-b' })
  expect(result.current.collapsed).toBe(false)
  rerender({ sessionKey: 'existing-a' })
  expect(result.current.collapsed).toBe(true)
  rerender({ sessionKey: null })
  expect(result.current.collapsed).toBe(false)
})

it('defaults collapsed locally on compact width without mutating desktop persistence (HADESK-369)', () => {
  $widthClass.set('compact')

  const { result, rerender } = renderHook(({ sessionKey }) => useStatusDrawer(sessionKey), {
    initialProps: { sessionKey: 'existing-a' as string | null }
  })

  expect(result.current.collapsed).toBe(true)
  expect($collapsedStatusDrawers.get()).toEqual([])

  // Expanding locally on compact does not write to desktop persistence.
  act(() => result.current.toggle())
  expect(result.current.collapsed).toBe(false)
  expect($collapsedStatusDrawers.get()).toEqual([])

  // Switching to another conversation on compact returns to the collapsed default.
  rerender({ sessionKey: 'existing-b' })
  expect(result.current.collapsed).toBe(true)

  // Resizing back to wide restores desktop persistence untouched.
  act(() => $widthClass.set('wide'))
  expect(result.current.collapsed).toBe(false)

  // Persisted desktop collapse still works on wide.
  act(() => result.current.toggle())
  expect(result.current.collapsed).toBe(true)
  expect($collapsedStatusDrawers.get().length).toBe(1)
})
