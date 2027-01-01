import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { en } from '@/i18n/en'
import { $freeTierStatus } from '@/store/free-tier'
import { $freeTierSignIn } from '@/store/free-tier-sign-in'
import { $globalNavCollapsed } from '@/store/global-nav'
import { setInterfaceMode } from '@/store/interface-mode'
import { markOnboardingDecided } from '@/store/onboarding-presence'
import type { FreeTierStatus } from '@/types/hermes'

import { $widthClass } from './breakpoints'
import { PortalFreeTierSignIn } from './portal-free-tier-sign-in'

const showSignIn = () => {
  act(() => $freeTierStatus.set({ available: true, has_guest: true } as FreeTierStatus))

  return screen.getByRole('button', { name: en.freeTier.signIn })
}

beforeEach(() => {
  markOnboardingDecided()
  $globalNavCollapsed.set(false)
  $widthClass.set('wide')
})

afterEach(() => {
  cleanup()
  $freeTierStatus.set(null)
  $freeTierSignIn.set({ status: 'closed' })
  $globalNavCollapsed.set(false)
  $widthClass.set('wide')
  setInterfaceMode('advanced')
})

describe('PortalFreeTierSignIn', () => {
  it.each(['simple', 'advanced'] as const)(
    'keeps the free tier Sign in on the rail in %s mode and opens the one sign-in dialog',
    mode => {
      setInterfaceMode(mode)
      render(<PortalFreeTierSignIn />)
      expect(screen.queryByRole('button', { name: en.freeTier.signIn })).toBeNull()

      act(() => $freeTierStatus.set({ available: false, has_guest: false } as FreeTierStatus))
      expect(screen.queryByRole('button', { name: en.freeTier.signIn })).toBeNull()

      const button = showSignIn()
      fireEvent.click(button)
      expect($freeTierSignIn.get().status).toBe('requested')
    }
  )

  it.each([
    ['the stored collapse', () => $globalNavCollapsed.set(true)],
    ['the compact width class', () => $widthClass.set('compact')]
  ])('keeps an accessible name under %s', (_, collapse) => {
    render(<PortalFreeTierSignIn />)
    act(collapse)
    const button = showSignIn()

    expect(button.getAttribute('aria-label')).toBe(en.freeTier.signIn)
  })
})
