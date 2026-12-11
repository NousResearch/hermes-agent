import { cleanup, render, waitFor } from '@testing-library/react'
import type { MutableRefObject } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { getLatestSessionMessages } from '@/hermes'
import {
  $activeSessionId,
  $messages,
  $resumeFailedSessionId,
  _resetSessionOwnerHintsForTests,
  setActiveSessionId,
  setMessages,
  setResumeFailedSessionId,
  setSessions
} from '@/store/session'
import { clearAllSessionStates } from '@/store/session-states'
import { loadTranscriptTail, saveTranscriptTail } from '@/store/transcript-tail-cache'

import type { ClientSessionState } from '../../../types'

import { ResumeHarness, storedSession } from './resume-test-harness'

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  deleteSession: vi.fn(),
  getSession: vi.fn(),
  getAllSessionMessages: vi.fn(),
  getLatestSessionMessages: vi.fn(),
  listAllProfileSessions: vi.fn(),
  setApiRequestProfile: vi.fn(),
  setSessionArchived: vi.fn()
}))

vi.mock('@/store/profile', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  ensureGatewayAgent: vi.fn().mockResolvedValue(undefined),
  ensureGatewayProfile: vi.fn().mockResolvedValue(undefined)
}))

vi.mock('@/store/gateway', async importOriginal => {
  const original = await importOriginal<Record<string, unknown>>()

  return {
    ...original,
    // Default-preserving spy: tests that route by the active source override it.
    activeGatewayConnectionId: vi.fn(original.activeGatewayConnectionId as () => null | string),
    requestGatewayForAgent: vi.fn(),
    requestGatewayForProfile: vi.fn(),
    retainGatewayForAgent: vi.fn(async () => () => undefined)
  }
})

vi.mock('@/components/pane-shell/tree/store', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  noteActiveTreeGroup: vi.fn(),
  revealTreePane: vi.fn()
}))

afterEach(() => {
  cleanup()
  setActiveSessionId(null)
  setMessages([])
  setResumeFailedSessionId(null)
  setSessions([])
  clearAllSessionStates()
  _resetSessionOwnerHintsForTests({ storage: true })
  vi.restoreAllMocks()
})

async function runResume(
  requestGateway: <T>(method: string, params?: Record<string, unknown>) => Promise<T>,
  options: {
    runtimeIdByStoredSessionIdRef?: MutableRefObject<Map<string, string>>
    sessionStateByRuntimeIdRef?: MutableRefObject<Map<string, ClientSessionState>>
  } = {}
): Promise<void> {
  let resume: ((storedSessionId: string, replaceRoute?: boolean) => Promise<unknown>) | null = null
  render(<ResumeHarness onReady={r => (resume = r)} requestGateway={requestGateway} {...options} />)
  await waitFor(() => expect(resume).not.toBeNull())
  await resume!('stored-1', true)
}

it('uses the reset target rather than the retained owner transcript on cold resume', async () => {
  saveTranscriptTail('stored-1', [{ id: 'old-cache', role: 'user', parts: [{ type: 'text', text: 'OLD_MARKER' }] }])
  setSessions([storedSession({ message_count: 4 })])
  vi.mocked(getLatestSessionMessages).mockImplementation(
    async id =>
      ({
        session_id: id,
        messages: id === 'stored-1' ? [{ id: 1, content: 'OLD_MARKER', role: 'user', timestamp: 1 }] : []
      }) as never
  )
  const requestGateway = vi.fn(
    async () =>
      ({
        session_id: 'runtime-1',
        stored_session_id: 'stored-1',
        transcript_target: 'fresh',
        messages: [],
        message_count: 0,
        info: {}
      }) as never
  )
  await runResume(requestGateway)
  expect($activeSessionId.get()).toBe('runtime-1')
  expect(JSON.stringify($messages.get())).not.toContain('OLD_MARKER')
  expect($resumeFailedSessionId.get()).toBeNull()
  expect(vi.mocked(getLatestSessionMessages).mock.calls.some(([id]) => id === 'fresh')).toBe(true)
  expect(JSON.stringify(loadTranscriptTail('stored-1'))).not.toContain('OLD_MARKER')
})
