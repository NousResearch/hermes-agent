// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import * as notifications from '@/store/notifications'
import { markOnboardingDecided } from '@/store/onboarding-presence'
import { $modelPickerOpen } from '@/store/session'

import { notifySetupReady } from './live-sync'
import {
  $desktopOnboarding,
  closeManualOnboarding,
  type DesktopOnboardingState,
  refreshOnboarding,
  requestDesktopOnboarding,
  resetBootRaceWindowForTests,
  startManualLocalEndpoint,
  startManualOnboarding
} from './onboarding'
import { dismissReadinessNotices, settleReadinessNotices } from './readiness-notices'

markOnboardingDecided()

const setUp = (patch: Partial<DesktopOnboardingState> = {}): DesktopOnboardingState => ({
  configured: true,
  flow: { status: 'idle' },
  mode: 'oauth',
  providers: null,
  reason: null,
  requested: false,
  firstRunSkipped: false,
  manual: false,
  localEndpoint: false,
  freeTierReady: false,
  ...patch
})

const DEAD_NOUS = { ok: false, provider: 'nous', error: 'No access token found for Nous Portal login.' }

const check = (runtimeCheck: Record<string, unknown>) =>
  refreshOnboarding({
    requestGateway: async method => (method === 'setup.status' ? { provider_configured: true } : runtimeCheck) as never
  })

beforeEach(() => {
  resetBootRaceWindowForTests()
  dismissReadinessNotices()
  notifications.clearNotifications()
  window.localStorage.clear()
  $desktopOnboarding.set(setUp())
  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: { api: async () => ({ providers: [] }) }
  })
})

afterEach(() => {
  window.localStorage.clear()
  $modelPickerOpen.set(false)
  vi.restoreAllMocks()
})

it('a dead sign-in beside a working provider keeps the app open and offers its models (#176266)', async () => {
  const notify = vi.spyOn(notifications, 'notify')
  await check({ ...DEAD_NOUS, other_provider: 'openrouter', other_provider_label: 'OpenRouter' })

  // First-time setup covers the app only on configured === false.
  expect($desktopOnboarding.get().configured).toBe(true)
  const notice = notify.mock.calls[0][0]
  expect(`${notice.title} ${notice.message}`).toMatch(/Nous Portal.*OpenRouter/)
  notice.action?.onClick()
  expect($modelPickerOpen.get()).toBe(true)
})

it('still opens setup when no other provider works, or when a message just failed for lack of one', async () => {
  await check(DEAD_NOUS)
  expect($desktopOnboarding.get().configured).toBe(false)

  $desktopOnboarding.set(setUp({ requested: true }))
  await check({ ...DEAD_NOUS, other_provider: 'openrouter', other_provider_label: 'OpenRouter' })
  expect($desktopOnboarding.get().configured).toBe(false)
})

const shown = () =>
  notifications.$notifications
    .get()
    .filter(item => /local-runtime-unavailable|chosen-provider-unavailable/.test(item.id))
    .map(item => `${item.title} ${item.message}`)

const WITH = (label: string) => ({ ...DEAD_NOUS, other_provider: label.toLowerCase(), other_provider_label: label })
const NOT_READY = {
  checksDisagree: true,
  provider: 'nous',
  ready: false,
  reason: null,
  source: 'runtime_check' as const
}
const LOCAL_DOWN = { ok: false, error: 'not running', error_code: 'local_runtime_unavailable' }

it('shows one readiness notice, and only while the latest check supports it', async () => {
  await check(WITH('DeepSeek'))
  expect(shown()).toEqual([expect.stringMatching(/DeepSeek/)])
  await check(WITH('OpenRouter'))
  expect(shown()).toEqual([expect.stringMatching(/OpenRouter/)])
  await check(LOCAL_DOWN)
  expect(shown()).toEqual([expect.stringMatching(/Local model/)])
  await check(WITH('DeepSeek'))
  expect(shown()).toEqual([expect.stringMatching(/DeepSeek/)])

  // The other key was removed: setup opens, and nothing claims beside it that a provider is connected.
  await check(DEAD_NOUS)
  expect($desktopOnboarding.get().configured).toBe(false)
  expect(shown()).toEqual([])
})

it('a returning user is told in the boot grace, once, and setup stays closed', async () => {
  notifySetupReady()
  await check(DEAD_NOUS)
  expect($desktopOnboarding.get().configured).toBe(true)
  expect(shown()).toEqual([])

  await check(WITH('DeepSeek'))
  expect($desktopOnboarding.get().configured).toBe(true)
  expect(shown()).toEqual([expect.stringMatching(/Nous Portal.*DeepSeek/)])

  // Closed by the user: the same answer does not bring it back, another one does.
  notifications.dismissNotification('chosen-provider-unavailable')
  await check(WITH('DeepSeek'))
  expect(shown()).toEqual([])
  await check(WITH('OpenRouter'))
  expect(shown()).toEqual([expect.stringMatching(/OpenRouter/)])
})

it.each([
  ['sign-in', () => startManualOnboarding()],
  ['the endpoint form', () => startManualLocalEndpoint()],
  ['setup after a failed message', () => requestDesktopOnboarding()]
])('opening %s takes the notice away, and no check brings it back meanwhile', async (_name, open) => {
  for (const answer of [WITH('DeepSeek'), LOCAL_DOWN]) {
    $desktopOnboarding.set(setUp())
    await check(answer)
    expect(shown()).toHaveLength(1)
    open()
    expect(shown()).toEqual([])
  }

  settleReadinessNotices({ ...NOT_READY, otherProvider: 'DeepSeek' }, false)
  expect(shown()).toEqual([])
})

it('after a cancelled sign-in the notice is back, unless the user had closed it', async () => {
  await check(WITH('DeepSeek'))
  startManualOnboarding()
  closeManualOnboarding()
  await check(WITH('DeepSeek'))
  expect(shown()).toEqual([expect.stringMatching(/DeepSeek/)])

  notifications.dismissNotification('chosen-provider-unavailable')
  startManualOnboarding()
  closeManualOnboarding()
  await check(WITH('DeepSeek'))
  expect(shown()).toEqual([])
})
