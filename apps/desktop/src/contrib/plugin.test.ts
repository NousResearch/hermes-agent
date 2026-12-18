// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { dispatchPluginNativeNotification } from '@/store/native-notifications'

import { emitGatewayEvent } from './events'
import { createPluginContext } from './plugin'
import { $pluginDecisions, $pluginRecords, publishPlugin } from './plugins-store'

vi.mock('@/store/native-notifications', () => ({ dispatchPluginNativeNotification: vi.fn() }))

describe('createPluginContext.onDispose', () => {
  it('collects arbitrary cleanups so the host runs them on deactivate', () => {
    const disposers: Array<() => void> = []
    const ctx = createPluginContext('demo', dispose => disposers.push(dispose))

    let cleaned = false
    ctx.onDispose(() => {
      cleaned = true
    })

    // The cleanup is tracked alongside contribution/socket disposers, so the
    // loader's deactivate (which runs every collected disposer) tears it down.
    expect(disposers).toHaveLength(1)
    disposers.forEach(dispose => dispose())
    expect(cleaned).toBe(true)
  })
})

describe('createPluginContext.onEvent', () => {
  it('retires the gateway listener with the plugin, even when subscribed after register()', () => {
    // Runtime plugins are re-imported as a fresh module on every hot reload; a
    // gateway subscription the loader cannot see outlives its incarnation and
    // one event then fires once per reload (#112366). The ctx door is tracked.
    const disposers: Array<() => void> = []
    const ctx = createPluginContext('demo', dispose => disposers.push(dispose))
    const seen: string[] = []

    // Deliberately outside any loader register() scope — the late-subscription case.
    ctx.onEvent('gateway.reconnecting', event => seen.push(event.type))
    emitGatewayEvent({ type: 'gateway.reconnecting', payload: { attempt: 1 } } as never)
    expect(seen).toEqual(['gateway.reconnecting'])

    disposers.forEach(dispose => dispose())
    emitGatewayEvent({ type: 'gateway.reconnecting', payload: { attempt: 2 } } as never)
    expect(seen).toEqual(['gateway.reconnecting'])
  })
})

describe('createPluginContext.os', () => {
  it('dispatches a native notification attributed to the plugin', () => {
    const ctx = createPluginContext('demo')
    ctx.os.notify({ body: 'b', title: 't' })
    expect(dispatchPluginNativeNotification).toHaveBeenCalledWith('demo', { body: 'b', title: 't' })
  })

  it('resolves false (never throws) when the desktop bridge is missing', async () => {
    const ctx = createPluginContext('demo')

    // jsdom has no window.hermesDesktop — the exact older-shell/browser case.
    await expect(ctx.os.openExternal('https://example.com')).resolves.toBe(false)
    await expect(ctx.os.revealPath('/tmp')).resolves.toBe(false)
    await expect(ctx.os.writeClipboard('hi')).resolves.toBe(false)
    // The pickers answer with a path, so their "unavailable" is null.
    await expect(ctx.os.pickSavePath()).resolves.toBeNull()
    await expect(ctx.os.pickOpenPath()).resolves.toBeNull()
  })

  it('file pickers return the chosen path, and null on cancel', async () => {
    const bridge = {
      selectPaths: vi.fn().mockResolvedValue(['/tmp/board.tar.gz']),
      selectSavePath: vi.fn().mockResolvedValue('/tmp/out.tar.gz')
    }

    ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = bridge

    try {
      const ctx = createPluginContext('demo')

      await expect(ctx.os.pickSavePath({ title: 'Save' })).resolves.toBe('/tmp/out.tar.gz')
      expect(bridge.selectSavePath).toHaveBeenCalledWith({ title: 'Save' })

      await expect(ctx.os.pickOpenPath({ title: 'Open' })).resolves.toBe('/tmp/board.tar.gz')
      expect(bridge.selectPaths).toHaveBeenCalledWith({ multiple: false, title: 'Open' })

      // Cancel: the save dialog resolves null, the open dialog an empty list.
      bridge.selectSavePath.mockResolvedValue(null)
      bridge.selectPaths.mockResolvedValue([])
      await expect(ctx.os.pickSavePath()).resolves.toBeNull()
      await expect(ctx.os.pickOpenPath()).resolves.toBeNull()
    } finally {
      delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
    }
  })

  it('file pickers degrade to null on an older shell that lacks them', async () => {
    ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = {}

    try {
      const ctx = createPluginContext('demo')
      await expect(ctx.os.pickSavePath()).resolves.toBeNull()
      await expect(ctx.os.pickOpenPath()).resolves.toBeNull()
    } finally {
      delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
    }
  })

  it('routes through the bridge and turns a bridge throw into false', async () => {
    const bridge = {
      openExternal: vi.fn().mockResolvedValue(undefined),
      revealPath: vi.fn().mockResolvedValue(true),
      writeClipboard: vi.fn().mockRejectedValue(new Error('nope'))
    }

    ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = bridge

    try {
      const ctx = createPluginContext('demo')
      await expect(ctx.os.openExternal('https://example.com')).resolves.toBe(true)
      expect(bridge.openExternal).toHaveBeenCalledWith('https://example.com')
      await expect(ctx.os.revealPath('/tmp')).resolves.toBe(true)
      await expect(ctx.os.writeClipboard('hi')).resolves.toBe(false)
    } finally {
      delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
    }
  })
})

// The plugin's own door to its backend document: the URL it embeds through
// SandboxedFrame. Bound to the plugin's namespace by construction (the ctx
// closure owns the id), refused while the plugin is off the inventory.
describe('createPluginContext.frameUrl', () => {
  afterEach(() => {
    $pluginRecords.set({})
    $pluginDecisions.set({})
  })

  it('resolves the panel document and its relative assets in this plugin namespace', () => {
    publishPlugin({ id: 'terminal', name: 'Terminal', kind: 'bundled', status: 'loaded' })
    const ctx = createPluginContext('terminal')

    // Default document, explicit path, and the asset a plugin document
    // references relatively — all inside `terminal`'s own namespace.
    expect(ctx.frameUrl()).toBe('hermes-plugin://terminal/panel')
    expect(ctx.frameUrl('/panel')).toBe('hermes-plugin://terminal/panel')
    expect(ctx.frameUrl('/assets/xterm.js')).toBe('hermes-plugin://terminal/assets/xterm.js')

    // A ctx never addresses another plugin: the id is the loader's, not a
    // caller's argument.
    expect(ctx.frameUrl('/panel')).not.toContain('kanban')
  })

  it('refuses while the plugin is disabled', () => {
    // The live disable path (Settings ▸ Plugins): the record stays in the
    // inventory and the persisted decision flips to false.
    publishPlugin({ id: 'terminal', name: 'Terminal', kind: 'bundled', status: 'disabled' })
    $pluginDecisions.set({ terminal: false })
    const ctx = createPluginContext('terminal')

    expect(() => ctx.frameUrl('/panel')).toThrow(/disabled/)
  })

  it('refuses for a plugin the inventory has never published', () => {
    const ctx = createPluginContext('ghost')

    expect(() => ctx.frameUrl('/panel')).toThrow(/not registered/)
  })

  it('refuses a path that escapes the namespace', () => {
    publishPlugin({ id: 'terminal', name: 'Terminal', kind: 'bundled', status: 'loaded' })
    const ctx = createPluginContext('terminal')

    expect(() => ctx.frameUrl('/../kanban/board')).toThrow()
    expect(() => ctx.frameUrl('https://evil.example/panel')).toThrow()
  })
})
