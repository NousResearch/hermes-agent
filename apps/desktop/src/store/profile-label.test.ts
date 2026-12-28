import { atom } from 'nanostores'
import { describe, expect, it, vi } from 'vitest'

vi.mock('@/store/gateway', () => ({ $gateway: atom(null) }))
vi.mock('@/hermes', () => ({ setApiRequestProfile: vi.fn() }))
vi.mock('@/lib/query-client', () => ({ invalidateProfileScopedQueries: vi.fn() }))
vi.mock('@/store/starmap', () => ({ reloadOpenStarmapGraph: vi.fn(), resetStarmapGraph: vi.fn() }))

const { profileLabel } = await import('./profile')

describe('profileLabel presentation-only names (#146434)', () => {
  it('prefers the Bot title over the core display name without touching identity', () => {
    const profile = Object.freeze({ name: 'u5c0f-u52a9-u624b', bot_title: '  小助手  ', display_name: 'Research' })

    expect(profileLabel(profile)).toBe('小助手')
    expect(profile.name).toBe('u5c0f-u52a9-u624b')
  })

  it('falls back to the core display name before the canonical id', () => {
    expect(profileLabel({ name: 'ops', bot_title: '  ', display_name: ' 運用担当 ' })).toBe('運用担当')
    expect(profileLabel({ name: 'ops', bot_title: ' ', display_name: ' ' })).toBe('ops')
  })
})
