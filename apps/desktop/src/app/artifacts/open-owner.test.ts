// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

import type { IndexedChat } from '@/app/artifacts/item-index-snapshot'
import { openFileItem } from '@/app/library/library-actions'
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

function indexedChat(record: ReturnType<typeof realRecord>): IndexedChat {
  return {
    connectionId: 'local',
    items: [record],
    key: 'local:default:artifact-session',
    lastActive: 1000,
    marker: null,
    profile: 'default',
    sessionId: 'artifact-session',
    title: 'Fixture',
    updatedAt: 1000
  }
}

afterEach(() => {
  $connection.set(null)
  window.document.documentElement.removeAttribute('data-hermes-desktop-host')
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

it('opens a local-owned file on this disk even from a remote window, through the Library entry point', async () => {
  const saveGatewayFile = vi.fn().mockResolvedValue({ saved: true })
  const openExternal = vi.fn()
  vi.stubGlobal('hermesDesktop', { saveGatewayFile, openExternal })
  $connection.set(connection('remote', 'hermes'))

  const record = realRecord('Saved to /home/ted/report.html')

  // The index built this record under the remote window's ambient mode: its
  // stored href targets the remote gateway, which is the defect under test.
  const url = new URL(record.href)

  expect(url.origin).toBe('http://gateway.example')
  expect(url.pathname).toBe('/api/files/download')
  expect(url.searchParams.get('path')).toBe('/home/ted/report.html')
  expect(url.searchParams.get('token')).toBe('secret-token')
  expect(url.searchParams.get('session_id')).toBe('artifact-session')

  await openFileItem(record, indexedChat(record))

  expect(saveGatewayFile).not.toHaveBeenCalled()
  expect(openExternal).toHaveBeenCalledWith('file:///home/ted/report.html')
})

it('saves a local-owned file through the gateway in the browser-hosted Desktop', async () => {
  const saveGatewayFile = vi.fn().mockResolvedValue({ saved: true })
  const openExternal = vi.fn()
  window.document.documentElement.dataset.hermesDesktopHost = 'browser'
  vi.stubGlobal('hermesDesktop', { saveGatewayFile, openExternal })
  $connection.set(connection('remote', 'local'))

  const record = realRecord('Saved to /home/ted/report.html')

  await openArtifactRecord(
    record,
    { owner: { connectionId: 'local', profile: 'default' }, profile: 'default', sessionId: 'artifact-session' },
    'Open failed'
  )

  expect(openExternal).not.toHaveBeenCalled()
  expect(saveGatewayFile).toHaveBeenCalledTimes(1)
  expect(saveGatewayFile.mock.calls[0]?.[0]).toMatchObject({
    connectionId: 'local',
    path: '/home/ted/report.html',
    profile: 'default',
    sessionId: 'artifact-session',
    suggestedName: 'report.html'
  })
})

it('keeps the gateway route for a local profile whose saved override points at another gateway', async () => {
  const saveGatewayFile = vi.fn().mockResolvedValue({ saved: true })
  const openExternal = vi.fn()
  vi.stubGlobal('hermesDesktop', { saveGatewayFile, openExternal })
  $connection.set({ mode: 'remote', profile: 'second', source: 'profile' } as never)

  const record = realRecord('Saved to /home/ted/report.html')

  await openArtifactRecord(
    record,
    { owner: { connectionId: 'local', profile: 'default' }, profile: 'default', sessionId: 'artifact-session' },
    'Open failed'
  )

  expect(openExternal).not.toHaveBeenCalled()
  expect(saveGatewayFile).toHaveBeenCalledTimes(1)
  expect(saveGatewayFile.mock.calls[0]?.[0]).toMatchObject({
    connectionId: 'local',
    path: '/home/ted/report.html'
  })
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
