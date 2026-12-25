// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

import { $connection } from '@/store/session'

import { type ArtifactRecord, openArtifactRecord } from './artifact-utils'

function artifact(value: string): ArtifactRecord {
  return {
    id: `s:${value}`,
    kind: 'file',
    value,
    href: `file://${value}`,
    label: value.split('/').pop() || value,
    sessionId: 'artifact-session',
    profile: 'default',
    sessionTitle: 'Fixture',
    timestamp: 1
  }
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
    baseUrl: 'http://localhost',
    token: '',
    wsUrl: ''
  }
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

  await openArtifactRecord(
    artifact('/opt/data/plans/neurotech-report.html'),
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

  await openArtifactRecord(
    artifact('/home/ted/report.html'),
    { owner: { connectionId: 'local', profile: 'default' }, profile: 'default', sessionId: 'artifact-session' },
    'Open failed'
  )

  expect(saveGatewayFile).not.toHaveBeenCalled()
  expect(openExternal).toHaveBeenCalledWith('file:///home/ted/report.html')
})
