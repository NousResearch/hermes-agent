import { cleanup } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { getSession } from '@/hermes'
import { en } from '@/i18n/en'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $profiles } from '@/store/profile'
import { $selectedStoredSessionId, setSessions } from '@/store/session'

import { actRender, Harness, type HarnessHandle, sessionInfo } from './index-test-utils'

vi.mock('@/hermes', () => ({
  getLatestSessionMessages: vi.fn(async () => ({ messages: [], session_id: 'session' })),
  getProfiles: vi.fn(async () => ({ profiles: [] })),
  getSession: vi.fn(),
  PROMPT_SUBMIT_REQUEST_TIMEOUT_MS: 1_800_000,
  setApiRequestProfile: vi.fn(),
  transcribeAudio: vi.fn()
}))

describe('/resume with a name or an id', () => {
  beforeEach(() => {
    setSessions(() => [sessionInfo({ id: '20260610_120000_abcdef', title: 'Loaded session' })])
  })

  afterEach(() => {
    cleanup()
    clearNotifications()
    $profiles.set([])
    $selectedStoredSessionId.set(null)
    vi.mocked(getSession).mockReset()
  })

  // #175892: resuming alone selects the chat and leaves the route on the old one, which then comes back.
  it('opens the chat a typed /resume name matches instead of resuming it in place', async () => {
    const openPickedSession = vi.fn()
    const resumeStoredSession = vi.fn()

    let handle: HarnessHandle | null = null
    await actRender(
      <Harness
        onReady={h => (handle = h)}
        openPickedSession={openPickedSession}
        refreshSessions={async () => undefined}
        requestGateway={vi.fn(async () => ({}) as never)}
        resumeStoredSession={resumeStoredSession}
      />
    )

    await handle!.submitText('/resume loaded sess')

    expect(openPickedSession).toHaveBeenCalledExactlyOnceWith('20260610_120000_abcdef')
    expect(resumeStoredSession).not.toHaveBeenCalled()
  })

  it('opens an exact session id that is not in the loaded sidebar cache, unless no such chat exists', async () => {
    const openPickedSession = vi.fn()
    const requestGateway = vi.fn(async () => ({}) as never)
    $profiles.set([{ name: 'default' } as never])
    vi.mocked(getSession).mockImplementation(async id => {
      if (id === '20260610_130000_123abc') {
        return sessionInfo({ id })
      }

      throw new Error(id === '20260610_140000_123abc' ? 'network down' : '404: Session not found')
    })

    let handle: HarnessHandle | null = null
    await actRender(
      <Harness
        onReady={h => (handle = h)}
        openPickedSession={openPickedSession}
        refreshSessions={async () => undefined}
        requestGateway={requestGateway}
      />
    )

    await handle!.submitText('/resume 20260610_130000_123abc')
    expect(openPickedSession).toHaveBeenLastCalledWith('20260610_130000_123abc')

    // A lookup that proves nothing still opens: the resume itself reports and retries.
    await handle!.submitText('/resume 20260610_140000_123abc')
    expect(openPickedSession).toHaveBeenLastCalledWith('20260610_140000_123abc')
    expect($notifications.get()).toEqual([])

    await handle!.submitText('/resume 20260610_150000_123abc')
    expect(openPickedSession).toHaveBeenCalledTimes(2)
    expect($notifications.get()).toEqual([expect.objectContaining({ kind: 'error', message: en.desktop.resumeFailed })])
    expect(requestGateway).not.toHaveBeenCalledWith('slash.exec', expect.anything())
  })

  it('leaves the user where they went while an unlisted id was being looked up', async () => {
    const openPickedSession = vi.fn()
    $selectedStoredSessionId.set('stored-a')
    vi.mocked(getSession).mockImplementation(async id => {
      $selectedStoredSessionId.set('stored-b')

      return sessionInfo({ id })
    })

    let handle: HarnessHandle | null = null
    await actRender(
      <Harness
        onReady={h => (handle = h)}
        openPickedSession={openPickedSession}
        refreshSessions={async () => undefined}
        requestGateway={vi.fn(async () => ({}) as never)}
      />
    )

    await handle!.submitText('/resume 20260610_130000_123abc')

    expect(openPickedSession).not.toHaveBeenCalled()
  })
})
