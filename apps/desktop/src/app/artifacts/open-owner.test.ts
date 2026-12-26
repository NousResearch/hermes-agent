// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

import { $connection } from '@/store/session'
import type { SessionInfo, SessionMessage } from '@/types/hermes'

import { collectArtifactsForSession, openArtifactRecord } from './artifact-utils'

function session(): SessionInfo {
  return {
    ended_at: null,
    id: 'artifact-session',
    input_tokens: 0,
    is_active: false,
    last_active: 1000,
    message_count: 1,
    model: null,
    output_tokens: 0,
    preview: null,
    source: null,
    started_at: 1000,
    title: 'Fixture',
    tool_call_count: 0
  }
}

function message(content: string): SessionMessage {
  return { role: 'assistant', timestamp: 1, content }
}

function connection(mode: 'local' | 'remote', connectionId: string) {
  return {
    isFullscreen: false,
    nativeOverlayWidth: 0,
    logs: [],
    windowButtonPosition: null,
    mode,
    connectionId,
    profile: 'default',
    baseUrl: 'http://gateway.example',
    token: mode === 'remote' ? 'secret-token' : '',
    wsUrl: ''
  }
}

function realRecord(content: string) {
  const [record] = collectArtifactsForSession(session(), [message(content)])

  expect(record).toBeDefined()

  return record!
}

afterEach(() => {
  $connection.set(null)
  vi.unstubAllGlobals()
  vi.clearAllMocks()
})

it('fetches a remote-owned file through its own gateway from a local window', async () => {
  const saveGatewayFile = vi.fn().mockResolvedValue({ saved: true })
  const openExternal = vi.fn()
  vi.stubGlobal('hermesDesktop', { saveGatewayFile, openExternal })
  $connection.set(connection('local', 'local'))

  const record = realRecord('Saved to /opt/data/plans/neurotech-report.html')

  await openArtifactRecord(
    record,
    { owner: { connectionId: 'hermes', profile: 'default' }, profile: 'default', sessionId: 'artifact-session' },
    'Open failed'
  )

  expect(openExternal).not.toHaveBeenCalled()
  expect(saveGatewayFile).toHaveBeenCalledTimes(1)
  expect(saveGatewayFile.mock.calls[0]?.[0]).toMatchObject({
    connectionId: 'hermes',
    path: '/opt/data/plans/neurotech-report.html',
    sessionId: 'artifact-session'
  })
})

it('opens a local-owned file on this disk even from a remote window', async () => {
  const saveGatewayFile = vi.fn().mockResolvedValue({ saved: true })
  const openExternal = vi.fn()
  vi.stubGlobal('hermesDesktop', { saveGatewayFile, openExternal })
  $connection.set(connection('remote', 'hermes'))

  const record = realRecord('Saved to /home/ted/report.html')

  // The index built this record under the remote window's ambient mode: its
  // stored href targets the remote gateway, which is the defect under test.
  expect(record.href).toBe(
    'http://gateway.example/api/files/download?path=%2Fhome%2Fted%2Freport.html&token=secret-token'
  )

  await openArtifactRecord(
    record,
    { owner: { connectionId: 'local', profile: 'default' }, profile: 'default', sessionId: 'artifact-session' },
    'Open failed'
  )

  expect(saveGatewayFile).not.toHaveBeenCalled()
  expect(openExternal).toHaveBeenCalledWith('file:///home/ted/report.html')
})

it('passes a local-owned home-relative path through for the main process to expand', async () => {
  const saveGatewayFile = vi.fn().mockResolvedValue({ saved: true })
  const openExternal = vi.fn()
  vi.stubGlobal('hermesDesktop', { saveGatewayFile, openExternal })
  $connection.set(connection('local', 'local'))

  const record = realRecord('Saved to ~/report.html')

  await openArtifactRecord(
    record,
    { owner: { connectionId: 'local', profile: 'default' }, profile: 'default', sessionId: 'artifact-session' },
    'Open failed'
  )

  expect(saveGatewayFile).not.toHaveBeenCalled()
  expect(openExternal).toHaveBeenCalledWith('~/report.html')
})
