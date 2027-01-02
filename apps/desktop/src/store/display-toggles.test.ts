// @vitest-environment jsdom
import { atom } from 'nanostores'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const $gateway = atom<unknown>(null)

const request = vi.fn(
  async (_connectionId: null | string, _profile: string, _method: string, _params?: Record<string, unknown>) =>
    undefined
)

// The viewed profile is not the launch profile: an unscoped write would land in
// the wrong config.yaml (#125969 class), so every push must be routed by profile.
vi.mock('@/store/gateway', () => ({
  $gateway,
  activeGatewayConnectionId: () => 'conn-a',
  activeGatewayProfileKey: () => 'work',
  activeGatewayRoute: () => ({ connectionId: 'conn-a', profile: 'work' }),
  requestGatewayForAgent: request,
  requestGatewayForProfile: vi.fn()
}))

const { mirrorDisplayToggle } = await import('./display-toggles')
const { $reactionsEnabled } = await import('./reactions-enabled')
const { $tipsEnabled } = await import('./tips')
const { $toursEnabled } = await import('./tours')

const STORAGE_KEY = 'hermes.desktop.test-toggle.v1'

const $enabled = atom(true)

mirrorDisplayToggle('display.test_toggle', STORAGE_KEY, $enabled)

const sets = () =>
  request.mock.calls
    .filter(([, , method]) => method === 'config.set')
    .map(([, profile, , params]) => ({ ...params, profile }))

beforeEach(() => {
  localStorage.clear()
  request.mockClear()
  $enabled.set(true)
  request.mockClear()
})

describe('display toggle mirror', () => {
  it('sends the user answer to the gateway when it changes', () => {
    $enabled.set(false)

    expect(sets()).toEqual([{ key: 'display.test_toggle', profile: 'work', value: 'false' }])
  })

  it('re-sends a touched setting to a gateway that has never seen it', () => {
    localStorage.setItem(STORAGE_KEY, 'false')
    $enabled.set(false)
    request.mockClear()

    $gateway.set({})

    expect(sets()).toEqual([{ key: 'display.test_toggle', profile: 'work', value: 'false' }])
  })

  it('leaves an untouched setting alone, so a hand-edited config.yaml wins', () => {
    $gateway.set({})

    expect(sets()).toEqual([])
  })
})

describe.each([
  ['reactions', $reactionsEnabled, 'hermes.desktop.reactions.v1', 'on', 'display.message_reactions'],
  ['tips', $tipsEnabled, 'hermes.desktop.tips.rotation.v1', 'false', 'display.in_app_tips'],
  ['tours', $toursEnabled, 'hermes.desktop.tours.v1', 'false', 'display.in_app_tours']
] as const)('%s, toggled in another window', (_name, $toggle, key, stored, configKey) => {
  it('follows without writing the config of the agent this window is on', () => {
    const before = $toggle.get()

    localStorage.setItem(key, stored)
    window.dispatchEvent(new StorageEvent('storage', { key }))

    expect($toggle.get()).toBe(!before)
    expect(sets()).toEqual([])

    // The next connect still sends it, and so does an answer given here.
    $gateway.set({})
    expect(sets()).toEqual([{ key: configKey, profile: 'work', value: String(!before) }])

    request.mockClear()
    $toggle.set(before)
    expect(sets()).toEqual([{ key: configKey, profile: 'work', value: String(before) }])
  })
})
