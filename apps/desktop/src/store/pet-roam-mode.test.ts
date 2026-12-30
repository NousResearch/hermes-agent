// @vitest-environment jsdom
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

// Stub heavy transitive imports of `./pet` so `vi.resetModules()` cold boots in milliseconds.
vi.mock('@/app/chat/session-view', () => ({
  PRIMARY_SESSION_VIEW: { $busy: atom(false) }
}))
vi.mock('@/store/focused-agent', () => ({
  $focusedAgentOwner: atom(null),
  $focusedAgentProfile: atom(''),
  $focusedWindowProfile: atom('')
}))
vi.mock('@/store/profile', () => ({
  $activeGatewayProfile: atom(''),
  normalizeProfileKey: (v: string) => v ?? ''
}))
vi.mock('@/store/session', () => ({
  $connection: atom(null)
}))

const ROAM_KEY = 'hermes.desktop.pet-roam.v1'
const SCOPE_KEY = 'hermes.desktop.pet-roam-scope.v1'
const LAYOUT_KEY = 'hermes.desktop.pet-chat-style.v1'

// Fresh module graph per call = a fresh app boot reading whatever is in storage.
async function boot() {
  vi.resetModules()

  return import('./pet')
}

describe('pet roam mode (off / window / desktop)', () => {
  beforeEach(() => window.localStorage.clear())
  afterEach(() => window.localStorage.clear())

  it('defaults to off, with window as the remembered scope', async () => {
    const pet = await boot()

    expect(pet.$petRoamMode.get()).toBe('off')
    expect(pet.$petRoamScope.get()).toBe('window')
  })

  it('treats a legacy `roam = true` install (no scope key) as window-only roaming — original behaviour, no migration', async () => {
    window.localStorage.setItem(ROAM_KEY, 'true')

    const pet = await boot()

    expect(pet.$petRoam.get()).toBe(true)
    expect(pet.$petRoamMode.get()).toBe('window')
  })

  it('keeps the original boolean key authoritative for the on/off control', async () => {
    const pet = await boot()

    pet.setPetRoam(true)
    expect(pet.$petRoamMode.get()).toBe('window')
    expect(window.localStorage.getItem(ROAM_KEY)).toBe('true')

    pet.setPetRoam(false)
    expect(pet.$petRoamMode.get()).toBe('off')
  })

  it('selecting a mode sets exactly one mode — window and desktop can never both be active', async () => {
    const pet = await boot()

    pet.setPetRoamMode('desktop')
    expect(pet.$petRoamMode.get()).toBe('desktop')

    pet.setPetRoamMode('window')
    expect(pet.$petRoamMode.get()).toBe('window')
    expect(pet.$petRoamScope.get()).toBe('window')

    pet.setPetRoamMode('off')
    expect(pet.$petRoamMode.get()).toBe('off')
  })

  it('turning roaming off remembers the last scope for when it is turned back on', async () => {
    const pet = await boot()

    pet.setPetRoamMode('desktop')
    pet.setPetRoam(false)
    expect(pet.$petRoamMode.get()).toBe('off')

    pet.setPetRoam(true)
    expect(pet.$petRoamMode.get()).toBe('desktop')
  })

  it.each(['off', 'window', 'desktop'] as const)('restores %s mode after a restart', async mode => {
    const first = await boot()
    first.setPetRoamMode(mode)

    const second = await boot()

    expect(second.$petRoamMode.get()).toBe(mode)
  })

  it('falls back to window for a corrupt stored scope instead of enabling desktop roaming', async () => {
    window.localStorage.setItem(ROAM_KEY, 'true')
    window.localStorage.setItem(SCOPE_KEY, 'everywhere')

    const pet = await boot()

    expect(pet.$petRoamMode.get()).toBe('window')
    expect(pet.parsePetRoamScope('desktop')).toBe('desktop')
    expect(pet.parsePetRoamScope(null)).toBe('window')
  })

  it('resolvePetRoamMode is the single (enabled, scope) -> mode table', async () => {
    const { resolvePetRoamMode } = await boot()

    expect(resolvePetRoamMode(false, 'desktop')).toBe('off')
    expect(resolvePetRoamMode(false, 'window')).toBe('off')
    expect(resolvePetRoamMode(true, 'window')).toBe('window')
    expect(resolvePetRoamMode(true, 'desktop')).toBe('desktop')
  })
})

describe('pet chatbox layout (pixel / hermes)', () => {
  beforeEach(() => window.localStorage.clear())
  afterEach(() => window.localStorage.clear())

  it('defaults to Pixel Art and carries over the previously saved style key', async () => {
    expect((await boot()).$petChatLayout.get()).toBe('pixel')

    window.localStorage.setItem(LAYOUT_KEY, 'hermes')
    expect((await boot()).$petChatLayout.get()).toBe('hermes')
  })

  it('persists across restarts', async () => {
    const first = await boot()
    first.setPetChatLayout('hermes')

    expect((await boot()).$petChatLayout.get()).toBe('hermes')
  })

  it('ignores unknown values', async () => {
    const { parsePetChatLayout } = await boot()

    expect(parsePetChatLayout('retro')).toBe('pixel')
    expect(parsePetChatLayout(undefined)).toBe('pixel')
    expect(parsePetChatLayout('hermes')).toBe('hermes')
  })

  it('switching layout leaves roaming mode, scope and the avatar-facing pet info untouched', async () => {
    const pet = await boot()

    pet.setPetRoamMode('desktop')
    pet.setPetInfo({ enabled: true, slug: 'cache-capy' })

    pet.setPetChatLayout('hermes')
    pet.setPetChatLayout('pixel')

    expect(pet.$petRoamMode.get()).toBe('desktop')
    expect(pet.$petRoamScope.get()).toBe('desktop')
    expect(pet.$petInfo.get().slug).toBe('cache-capy')
    expect(window.localStorage.getItem(ROAM_KEY)).toBe('true')
    expect(window.localStorage.getItem(SCOPE_KEY)).toBe('desktop')
  })

  it('switching roaming mode leaves the layout untouched', async () => {
    const pet = await boot()

    pet.setPetChatLayout('hermes')
    pet.setPetRoamMode('window')
    pet.setPetRoamMode('desktop')
    pet.setPetRoamMode('off')

    expect(pet.$petChatLayout.get()).toBe('hermes')
  })
})
