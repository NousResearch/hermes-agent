import { afterEach, describe, expect, it, vi } from 'vitest'

import { sha256Hex } from './widget-turn-marker'

function bridge(overrides: Record<string, unknown> = {}) {
  Object.defineProperty(globalThis, 'window', {
    configurable: true,
    value: {
      hermesDesktop: {
        getVersion: async () => ({ clientVersion: '0.23.5', appVersion: '0.23.5 (2026.9.24)', commit: 'a428f5344f77' }),
        getMachineProfile: async () => ({ platform: 'darwin', release: '25.6.0', arch: 'arm64' }),
        ...overrides,
      },
    },
  })
}

function resetIdentity() {
  vi.resetModules()
}

afterEach(() => {
  delete (globalThis as { window?: unknown }).window
})

describe('the desktop marker', () => {
  it('says this app draws no widgets, and names itself honestly', async () => {
    bridge()
    resetIdentity()
    const client = await (await import('./widget-turn-marker')).widgetClient()

    expect(client).toMatchObject({
      id: 'hermes-app',
      version: '0.23.5',
      build: 'a428f5344f77',
      os: 'macOS',
      os_version: '25.6.0',
      device: 'mac',
    })
    expect(client?.renders).not.toContain('widgets')
    expect(client?.renders).toContain('markdown')
  })

  it('files one command carrying the turn text hash', async () => {
    bridge()
    resetIdentity()
    const request = vi.fn(async () => ({ ok: true }))
    const { fileWidgetTurnMarker: file } = await import('./widget-turn-marker')

    await file(request, 'sess-1', 'check the vault')

    expect(request).toHaveBeenCalledTimes(1)
    const [method, params] = request.mock.calls[0] as unknown as [string, Record<string, string>]

    expect(method).toBe('command.dispatch')
    expect(params.session_id).toBe('sess-1')
    expect(params.name).toBe('app-widgets')

    const arg = String(params.arg)
    expect(arg.startsWith('client {')).toBe(true)
    const args = JSON.parse(arg.slice('client '.length))

    expect(args.session_id).toBe('sess-1')
    expect(args.turn.text_sha256).toBe(await sha256Hex('check the vault'))
    expect(args.client.renders).not.toContain('widgets')
  })

  it('never costs the send: a refused request is swallowed', async () => {
    bridge()
    resetIdentity()

    const request = vi.fn(async () => {
      throw new Error('backend refused')
    })

    const { fileWidgetTurnMarker: file } = await import('./widget-turn-marker')

    await expect(file(request, 'sess-1', 'hello')).resolves.toBeUndefined()
  })

  it('files nothing for an empty turn', async () => {
    bridge()
    resetIdentity()
    const request = vi.fn(async () => ({ ok: true }))
    const { fileWidgetTurnMarker: file } = await import('./widget-turn-marker')

    await file(request, 'sess-1', '')

    expect(request).not.toHaveBeenCalled()
  })

  it('reports a labelled build by its release core, not by its provenance suffix', async () => {
    bridge({ getVersion: async () => ({ clientVersion: '0.23.5+commit.20261129T211500Z' }) })
    resetIdentity()

    expect((await (await import('./widget-turn-marker')).widgetClient())?.version).toBe('0.23.5')
  })

  it('drops a machine it cannot name rather than guessing a platform', async () => {
    bridge({ getMachineProfile: async () => ({ platform: 'freebsd', release: '14.0' }) })
    resetIdentity()

    expect(await (await import('./widget-turn-marker')).widgetClient()).toBeNull()
  })
})
