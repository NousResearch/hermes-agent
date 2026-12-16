import { act, cleanup, render, waitFor } from '@testing-library/react'
import { useCallback } from 'react'
import { HashRouter, useLocation, useNavigate } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { useBrowserDraftUrlSync, useFreshSessionRequest } from '@/app/contrib/wiring-effects'
import { NEW_CHAT_ROUTE } from '@/app/routes'
import { captureFreshDraftSendOwner, freshDraftSendRefused } from '@/app/session/fresh-draft-send-guard'
import { serveFreshDraftKey } from '@/app/session/hooks/use-session-actions/fresh-draft-handoff'
import { clearSessionDraft, freshDraftScope, stashSessionDraft, takeSessionDraft } from '@/store/composer'
import { clearProfilePick } from '@/store/default-profile'
import { _resetDraftUrlSyncForTests } from '@/store/draft-url-sync'
import { resetParkedFreshDrafts } from '@/store/fresh-draft-owners'
import type * as GatewayStore from '@/store/gateway'
import { $gateway } from '@/store/gateway'
import type * as NotificationsStore from '@/store/notifications'
import { setActiveSessionId, setSelectedStoredSessionId } from '@/store/session'
import { deferred } from '@/test/deferred'

const ensureGatewayForAgent = vi.hoisted(() => vi.fn())
const ensureGatewayForProfile = vi.hoisted(() => vi.fn())
const activeConnection = vi.hoisted(() => ({ current: 'local' }))
const activeProfile = vi.hoisted(() => ({ current: 'default' }))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<typeof GatewayStore>()),
  activeGatewayConnectionId: () => activeConnection.current,
  activeGatewayProfileKey: () => activeProfile.current,
  ensureGatewayForAgent: (...args: unknown[]) => ensureGatewayForAgent(...args),
  ensureGatewayForProfile: (...args: unknown[]) => ensureGatewayForProfile(...args)
}))

vi.mock('@/store/notifications', async importOriginal => ({
  ...(await importOriginal<typeof NotificationsStore>()),
  notifyError: vi.fn()
}))

import { $activeGatewayProfile, newChatOwnerKey, newSessionInProfile, pinNewChatRoute } from '@/store/profile'
import { $profileSwitchFailure } from '@/store/profile-switch-state'

const HOME_OWNER = 'hosted-a::alpha'
const RESEARCH_OWNER = '@profile-door::research'

// The chat controller's fresh-draft step (key rotation included), without the rest of the view.
function FreshDraftHarness() {
  const location = useLocation()
  const navigate = useNavigate()

  const startFreshSessionDraft = useCallback(
    (options: boolean | { preserveRoute?: boolean; resumeOwnerDraft?: string }) => {
      const opts = typeof options === 'boolean' ? {} : options
      serveFreshDraftKey(opts.resumeOwnerDraft)

      if (!opts.preserveRoute) {
        void navigate(NEW_CHAT_ROUTE, { replace: true })
      }
    },
    [navigate]
  )

  useFreshSessionRequest(startFreshSessionDraft)
  useBrowserDraftUrlSync(navigate, location.pathname, null, null)

  return null
}

const type = (text: string) => stashSessionDraft(freshDraftScope(), text, [])
const onScreen = () => takeSessionDraft(freshDraftScope()).text

const settle = async () => {
  for (let i = 0; i < 3; i += 1) {
    await new Promise(resolve => setTimeout(resolve, 0))
  }
}

// Home's draft is on screen; Research is picked, Research's own words typed while it dials, then
// the dial fails and rolls the composer back to Home. Returns the failed pick's Retry.
async function failResearchPick(): Promise<() => void> {
  type('home words')
  const pick = deferred<void>()
  ensureGatewayForProfile.mockImplementationOnce(async () => pick.promise)

  act(() => {
    newSessionInProfile('research')
  })
  expect(newChatOwnerKey()).toBe(RESEARCH_OWNER)
  expect(onScreen()).toBe('')
  type('research words')
  await waitFor(() => expect(ensureGatewayForProfile).toHaveBeenCalledWith('research'))

  await act(async () => {
    pick.reject(new Error('research offline'))
    await settle()
  })

  expect(newChatOwnerKey()).toBe(HOME_OWNER)
  expect(onScreen()).toBe('home words')
  const retry = $profileSwitchFailure.get()?.retry

  expect(retry).toBeTypeOf('function')

  return retry!
}

beforeEach(() => {
  _resetDraftUrlSyncForTests()
  resetParkedFreshDrafts()
  clearProfilePick()
  $gateway.set(null)
  activeConnection.current = 'local'
  activeProfile.current = 'default'
  $activeGatewayProfile.set('default')
  ensureGatewayForAgent.mockReset().mockImplementation(async (connectionId: string, profile: string) => {
    activeConnection.current = connectionId
    activeProfile.current = profile

    return true
  })
  ensureGatewayForProfile.mockReset().mockImplementation(async (profile: string) => {
    activeConnection.current = 'local'
    activeProfile.current = profile
  })
  window.document.documentElement.dataset.hermesDesktopHost = 'browser'
  window.history.replaceState(null, '', '/#/?connection=hosted-a&profile=alpha')
  setSelectedStoredSessionId(null)
  setActiveSessionId(null)
  clearSessionDraft(freshDraftScope())
  render(
    <HashRouter>
      <FreshDraftHarness />
    </HashRouter>
  )
  // The URL's Home owner, as route resume pins it on load.
  pinNewChatRoute({ connectionId: 'hosted-a', profile: 'alpha' })
})

afterEach(async () => {
  await act(async () => {
    await new Promise(resolve => setTimeout(resolve, 0))
  })
  cleanup()
  _resetDraftUrlSyncForTests()
  resetParkedFreshDrafts()
  clearProfilePick()
  $gateway.set(null)
  delete window.document.documentElement.dataset.hermesDesktopHost
  window.history.replaceState(null, '', '/#/')
})

describe('Retry after a failed new-chat pick rolled the draft back', () => {
  it('hands the composer to the retried owner, so Send carries only its own words', async () => {
    const retry = await failResearchPick()
    const landed = deferred<void>()
    ensureGatewayForProfile.mockImplementationOnce(async (profile: string) => {
      await landed.promise
      activeProfile.current = profile
    })

    act(() => retry())

    try {
      // While the retry dials, the composer already belongs to Research: Home's words are parked.
      expect(newChatOwnerKey()).toBe(RESEARCH_OWNER)
      expect(onScreen()).toBe('research words')
    } finally {
      await act(async () => {
        landed.resolve()
        await settle()
      })
    }

    expect($activeGatewayProfile.get()).toBe('research')
    const send = captureFreshDraftSendOwner()

    expect(send.draftOwner).toBe(RESEARCH_OWNER)
    expect(takeSessionDraft(send.draftKey).text).toBe('research words')
    expect(freshDraftSendRefused(send)).toBe(false)
  })

  it('rolls back to Home again when the Retry fails too, and a later Retry still lands on Research', async () => {
    const retry = await failResearchPick()
    ensureGatewayForProfile.mockImplementationOnce(async () => {
      throw new Error('still offline')
    })

    await act(async () => {
      retry()
      await settle()
    })

    expect(newChatOwnerKey()).toBe(HOME_OWNER)
    expect(onScreen()).toBe('home words')

    await act(async () => {
      $profileSwitchFailure.get()?.retry()
      await settle()
    })

    expect($activeGatewayProfile.get()).toBe('research')
    expect(newChatOwnerKey()).toBe(RESEARCH_OWNER)
    expect(onScreen()).toBe('research words')
  })

  it('leaves a newer pick draft alone when the Retry it superseded fails late', async () => {
    const retry = await failResearchPick()
    const retried = deferred<void>()
    ensureGatewayForProfile.mockImplementationOnce(async () => retried.promise)

    act(() => retry())
    expect(onScreen()).toBe('research words')
    await waitFor(() => expect(ensureGatewayForProfile).toHaveBeenCalledTimes(2))

    await act(async () => {
      newSessionInProfile('writing')
      await settle()
    })
    type('writing words')
    const writingKey = freshDraftScope()

    await act(async () => {
      retried.reject(new Error('research offline'))
      await settle()
    })

    // The superseded Retry neither rolls back to Home nor leaves a Retry that could hand off later.
    expect(newChatOwnerKey()).toBe('@profile-door::writing')
    expect(freshDraftScope()).toBe(writingKey)
    expect(onScreen()).toBe('writing words')
    expect($profileSwitchFailure.get()?.profile).not.toBe('research')
  })
})
