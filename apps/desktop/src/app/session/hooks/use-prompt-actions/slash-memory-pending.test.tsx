// @vitest-environment jsdom
import { act, cleanup } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { $apiRequestScope, freezeCapabilityScope, profileScopeKey } from '@/api/client'
import { getPendingMemoryWrites } from '@/hermes'
import { isMissingPendingMemoryEndpoint } from '@/lib/pending-memory-endpoint'
import { $pendingMemoryDialog, closePendingMemoryDialog } from '@/store/pending-memory'

import { actRender, Harness, type HarnessHandle } from './index-test-utils'

vi.mock('@/hermes', () => ({
  getHermesConfig: vi.fn(async () => ({ display: { timestamps: false } })),
  getHermesConfigDefaults: vi.fn(async () => ({})),
  getLatestSessionMessages: vi.fn(async () => ({ messages: [], session_id: 'session' })),
  getPendingMemoryWrites: vi.fn(),
  getProfiles: vi.fn(async () => ({ profiles: [{ name: 'alpha' }] })),
  getSession: vi.fn(),
  PROMPT_SUBMIT_REQUEST_TIMEOUT_MS: 1_800_000,
  setApiRequestProfile: vi.fn(),
  transcribeAudio: vi.fn()
}))

const queue = { items: [], write_approval: true }

type RequestGateway = (method: string, params?: Record<string, unknown>) => Promise<unknown>

const openHarness = async (requestGateway: RequestGateway) => {
  let handle: HarnessHandle | null = null

  await actRender(
    <Harness
      onReady={value => {
        handle = value
      }}
      refreshSessions={async () => undefined}
      requestGateway={requestGateway as never}
    />
  )

  return handle!
}

afterEach(() => {
  cleanup()
  closePendingMemoryDialog()
  $apiRequestScope.set({ connectionId: null, profile: null })
  vi.clearAllMocks()
})

it('opens the review dialog from /memory pending after one successful read, never reaching slash.exec', async () => {
  vi.mocked(getPendingMemoryWrites).mockResolvedValue(queue as never)
  const requestGateway = vi.fn(async () => ({}) as never)
  const handle = await openHarness(requestGateway)

  await handle.submitText('/memory pending')

  await vi.waitFor(() => expect($pendingMemoryDialog.get().open).toBe(true))
  expect(getPendingMemoryWrites).toHaveBeenCalledTimes(1)
  expect($pendingMemoryDialog.get().initialData).toEqual(queue)
  expect(requestGateway).not.toHaveBeenCalledWith('slash.exec', expect.anything())
  expect(requestGateway).not.toHaveBeenCalledWith('command.dispatch', expect.anything())
})

it('opens the review dialog from a bare /memory', async () => {
  vi.mocked(getPendingMemoryWrites).mockResolvedValue(queue as never)
  const handle = await openHarness(vi.fn(async () => ({}) as never))

  await handle.submitText('/memory')

  await vi.waitFor(() => expect($pendingMemoryDialog.get().open).toBe(true))
})

it('freezes the queue owner at open time so a profile switch cannot retarget its actions', async () => {
  vi.mocked(getPendingMemoryWrites).mockResolvedValue(queue as never)
  $apiRequestScope.set({ connectionId: 'local', profile: 'alpha' })
  const handle = await openHarness(vi.fn(async () => ({}) as never))

  await handle.submitText('/memory pending')
  await vi.waitFor(() => expect($pendingMemoryDialog.get().open).toBe(true))

  // A fresh draft has no owner of its own: the ambient pair is pinned at open.
  expect(freezeCapabilityScope($pendingMemoryDialog.get().profile)).toEqual({
    connectionId: 'local',
    profile: 'alpha'
  })

  $apiRequestScope.set({ connectionId: 'remote-b', profile: 'beta' })

  expect($pendingMemoryDialog.get().profile).toEqual({ connectionId: 'local', profile: 'alpha' })
  expect(profileScopeKey(freezeCapabilityScope($pendingMemoryDialog.get().profile))).toBe('local::alpha')
})

it('drops a pending read that resolves after the profile switched', async () => {
  const pending = Promise.withResolvers<typeof queue>()
  vi.mocked(getPendingMemoryWrites).mockReturnValue(pending.promise as never)
  $apiRequestScope.set({ connectionId: 'local', profile: 'alpha' })
  const handle = await openHarness(vi.fn(async () => ({}) as never))

  const submitting = handle.submitText('/memory pending')

  await vi.waitFor(() => expect(getPendingMemoryWrites).toHaveBeenCalledTimes(1))
  $apiRequestScope.set({ connectionId: 'remote-b', profile: 'beta' })

  await act(async () => {
    pending.resolve(queue as never)
    await pending.promise
  })
  await submitting

  expect($pendingMemoryDialog.get().open).toBe(false)
})

it('falls back to the backend output on an older runtime without the pending endpoint', async () => {
  vi.mocked(getPendingMemoryWrites).mockRejectedValue(
    Object.assign(new Error('404: {"detail":"Not Found"}'), { statusCode: 404 })
  )
  const requestGateway = vi.fn(
    async (method: string) => (method === 'slash.exec' ? { output: 'No memory writes are pending.' } : {}) as never
  )
  const handle = await openHarness(requestGateway)

  await handle.submitText('/memory pending')

  await vi.waitFor(() =>
    expect(requestGateway).toHaveBeenCalledWith('slash.exec', expect.objectContaining({ command: 'memory pending' }))
  )
  expect($pendingMemoryDialog.get().open).toBe(false)
  expect(requestGateway).toHaveBeenCalledWith('slash.exec', expect.anything())
})

it('leaves every other /memory subcommand on the backend', async () => {
  const requestGateway = vi.fn(
    async (method: string) => (method === 'slash.exec' ? { output: 'approved' } : {}) as never
  )
  const handle = await openHarness(requestGateway)

  await handle.submitText('/memory approve 2d143d90')

  await vi.waitFor(() => expect(requestGateway).toHaveBeenCalledWith('slash.exec', expect.anything()))
  expect(getPendingMemoryWrites).not.toHaveBeenCalled()
  expect($pendingMemoryDialog.get().open).toBe(false)
})

it('treats only a missing route as the older-runtime fallback', () => {
  expect(isMissingPendingMemoryEndpoint(Object.assign(new Error('nope'), { statusCode: 404 }))).toBe(true)
  expect(isMissingPendingMemoryEndpoint(Object.assign(new Error('nope'), { statusCode: 405 }))).toBe(true)
  expect(isMissingPendingMemoryEndpoint(new Error('404: {"detail":"Not Found"}'))).toBe(true)
  expect(
    isMissingPendingMemoryEndpoint(
      new Error(
        'Error invoking remote method \'hermes:api\': Error: 404: {"detail":"No such API endpoint: /api/memory/pending"}'
      )
    )
  ).toBe(true)
  expect(
    isMissingPendingMemoryEndpoint(
      new Error('Error invoking remote method \'hermes:api\': Error: 405: {"detail":"Method Not Allowed"}')
    )
  ).toBe(true)
  expect(
    isMissingPendingMemoryEndpoint(
      new Error('Expected JSON from /api/memory/pending. The endpoint is likely missing on the Hermes backend.')
    )
  ).toBe(true)
  expect(isMissingPendingMemoryEndpoint(Object.assign(new Error('nope'), { statusCode: 500 }))).toBe(false)
  expect(isMissingPendingMemoryEndpoint(new Error('offline'))).toBe(false)
})
