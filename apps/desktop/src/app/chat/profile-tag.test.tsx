import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { profileColor } from '@/lib/profile-color'

import { ProfileIdentity } from './profile-tag'

afterEach(cleanup)

vi.mock('@/i18n', () => ({
  useI18n: () => ({
    t: {
      sidebar: {
        row: {
          ownedByProfile: (name: string) => `Profile: ${name}`
        }
      }
    }
  })
}))

vi.mock('@/store/profile', async () => {
  const { atom } = await import('nanostores')

  return {
    $profileColors: atom<Record<string, string>>({}),
    defaultAgentDisplayName: (key: string) => key,
    normalizeProfileKey: (key: unknown) => (typeof key === 'string' ? key.trim().toLowerCase() : '')
  }
})

// jsdom normalizes colour values on assignment (hsl() becomes rgb()), so the
// expectations read the colour back from a probe element styled the same way
// instead of hand-computing the conversion.
function normalizedBackground(value: string): string {
  const probe = render(<span style={{ background: value }} />)

  return (probe.container.querySelector('span')?.style?.background) ?? ''
}

describe('ProfileIdentity', () => {
  it('renders the rail in the profile color with the tag column label', () => {
    render(<ProfileIdentity profile="Fathom" />)

    const mark = screen.getByRole('img', { name: 'Profile: fathom' })
    const rail = mark.firstElementChild as HTMLElement
    expect(rail.getAttribute('aria-hidden')).toBe('true')
    expect(rail.style.background).toBe(normalizedBackground(profileColor('fathom') as string))

    expect(screen.getByText('FAT')).toBeTruthy()
  })

  it('honors a user color override for the rail', async () => {
    const profileStore = await import('@/store/profile')
    profileStore.$profileColors.set({ fathom: 'hsl(0 84% 64%)' })

    render(<ProfileIdentity profile="Fathom" />)

    const rail = screen.getByRole('img', { name: 'Profile: fathom' }).firstElementChild as HTMLElement
    expect(rail.style.background).toBe(normalizedBackground('hsl(0 84% 64%)'))

    profileStore.$profileColors.set({})
  })

  it('renders neutral when the row is gated past the default profile', () => {
    render(<ProfileIdentity profile="default" />)

    const rail = screen.getByRole('img', { name: 'Profile: default' }).firstElementChild as HTMLElement
    expect(rail.style.background).toBe('var(--ui-text-quaternary)')
    expect(screen.getByText('DEF')).toBeTruthy()
  })
})
