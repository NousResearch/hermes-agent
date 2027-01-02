import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import type { Session } from 'electron'
import { afterEach, describe, expect, it, type Mock, vi } from 'vitest'

import type { PreviewUblockExtension } from './preview-ublock'
import { createPreviewUblockRuntime, type PreviewUblockRuntimeSession } from './preview-ublock-runtime'

const temporaryPaths: string[] = []
// What the extension reports as on. Chromium keeps it across launches, as this does across runtimes.
let enabledRulesets: string[] = ['ads']

function extensionFixture(): string {
  const fixture = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-preview-ublock-runtime-'))
  temporaryPaths.push(fixture)
  fs.writeFileSync(
    path.join(fixture, 'manifest.json'),
    JSON.stringify({
      declarative_net_request: {
        rule_resources: [
          { enabled: true, id: 'ads', path: 'ads.json' },
          { enabled: false, id: 'annoyances', path: 'annoyances.json' }
        ]
      }
    })
  )
  for (const name of ['ads', 'annoyances']) {
    fs.writeFileSync(
      path.join(fixture, `${name}.json`),
      JSON.stringify([{ action: { type: 'block' }, condition: { urlFilter: `||${name}.example^` } }])
    )
  }

  return fixture
}

function session(): PreviewUblockRuntimeSession {
  const extensions = new Map<string, PreviewUblockExtension>()
  let nextId = 0
  const webRequest = {
    onBeforeRequest: vi.fn(),
    onCompleted: vi.fn(),
    onErrorOccurred: vi.fn(),
    onHeadersReceived: vi.fn(),
    removeCompletedListener: vi.fn(),
    removeListener: vi.fn()
  }

  return {
    extensions: {
      getAllExtensions: () => [...extensions.values()],
      getExtension: (id: string) => extensions.get(id) ?? null,
      loadExtension: async (extensionPath: string) => {
        const extension = {
          id: `ublock-${++nextId}`,
          manifest: { version: '2026.825.1619' },
          path: extensionPath,
          url: `chrome-extension://ublock-${nextId}`
        }
        extensions.set(extension.id, extension)

        return extension
      },
      removeExtension: (id: string) => extensions.delete(id)
    },
    webRequest
  }
}

interface WebRequestMock {
  onBeforeRequest: Mock<
    (filter: { urls: string[] }, listener: (details: object, callback: (response: { cancel: boolean }) => void) => void) => void
  >
}

function runtime(
  settingsPath: string,
  installerResolve: unknown = { path: extensionFixture(), version: '2026.825.1619' }
) {
  const logs: string[] = []
  const previewSession = session()
  const installer = { resolve: vi.fn().mockResolvedValue(installerResolve) }
  const runtime = createPreviewUblockRuntime({
    createBootstrapWindow: () => ({
      destroy: vi.fn(),
      executeJavaScript: vi.fn().mockImplementation(async () => [...enabledRulesets]),
      loadURL: vi.fn().mockResolvedValue(undefined)
    }),
    createInstaller: () => installer,
    createPopupWindow: () => {
      throw new Error('popup not used by this test')
    },
    getOwnerWebContents: () => null,
    getStateWindows: () => [],
    log: message => logs.push(message),
    openExternal: () => true,
    previewSession,
    settingsPath,
    userDataPath: path.dirname(settingsPath)
  })

  // Whether the latest listener cancels a Preview webview's request for this host.
  const cancels = (host: string): boolean => {
    const [filter, listener] = vi.mocked(previewSession.webRequest as never as WebRequestMock).onBeforeRequest.mock.lastCall!
    const callback = vi.fn()

    if (filter.urls.length === 1) {
      return false
    }

    listener({ url: `https://${host}/x.png`, webContents: { getType: () => 'webview' }, webContentsId: 1 }, callback)

    return callback.mock.calls[0][0].cancel
  }

  return { cancels, installer, logs, previewSession, runtime }
}

afterEach(() => {
  for (const temporaryPath of temporaryPaths.splice(0)) {
    fs.rmSync(temporaryPath, { force: true, recursive: true })
  }
})

describe('preview uBlock runtime', () => {
  it('composes lifecycle helpers and preserves enable persistence rules', async () => {
    const settingsDirectory = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-preview-ublock-settings-'))
    temporaryPaths.push(settingsDirectory)
    const settingsPath = path.join(settingsDirectory, 'preview-ublock.json')
    const owner = runtime(settingsPath)

    await expect(owner.runtime.initialize()).resolves.toMatchObject({ enabled: false, available: false })
    await expect(owner.runtime.setEnabled(true)).resolves.toMatchObject({ enabled: true, available: true })
    expect(owner.installer.resolve).toHaveBeenCalledWith('pinned', expect.any(Object))
    await expect(owner.runtime.setEnabled(false)).resolves.toMatchObject({ enabled: false, available: false })
    // The list selection outlives the toggle; only the flag flips.
    expect(JSON.parse(fs.readFileSync(settingsPath, 'utf8'))).toMatchObject({ enabled: false })

    await owner.runtime.dispose()
    await owner.runtime.dispose()
  })

  it('resets a stale enabled preference when cached activation fails', async () => {
    const settingsDirectory = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-preview-ublock-settings-'))
    temporaryPaths.push(settingsDirectory)
    const settingsPath = path.join(settingsDirectory, 'preview-ublock.json')
    fs.writeFileSync(settingsPath, JSON.stringify({ enabled: true }))
    const owner = runtime(settingsPath, null)

    await expect(owner.runtime.initialize()).resolves.toMatchObject({ enabled: false, available: false })
    expect(JSON.parse(fs.readFileSync(settingsPath, 'utf8'))).toEqual({ enabled: false })
    expect(owner.logs).toContain('[preview] uBlock Origin Lite cache unavailable; content blocking remains disabled')
  })

  it('filters by the selected lists, after a change and after a restart', async () => {
    const settingsDirectory = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-preview-ublock-settings-'))
    temporaryPaths.push(settingsDirectory)
    const settingsPath = path.join(settingsDirectory, 'preview-ublock.json')
    const release = { path: extensionFixture(), version: '2026.825.1619' }
    enabledRulesets = ['ads']
    const first = runtime(settingsPath, release)

    await first.runtime.initialize()
    await first.runtime.setEnabled(true)
    expect([first.cancels('ads.example'), first.cancels('annoyances.example')]).toEqual([true, false])

    // The user swaps lists on the dashboard.
    enabledRulesets = ['annoyances']
    await first.runtime.readRulesets({
      executeJavaScript: async () => enabledRulesets,
      session: first.previewSession as unknown as Session
    })
    expect([first.cancels('ads.example'), first.cancels('annoyances.example')]).toEqual([false, true])
    await first.runtime.dispose()

    // Next launch: the saved selection is in force before the extension is asked again.
    expect(JSON.parse(fs.readFileSync(settingsPath, 'utf8')).rulesets).toEqual({ '': ['annoyances'] })
    const second = runtime(settingsPath, release)
    await second.runtime.initialize()
    expect([second.cancels('ads.example'), second.cancels('annoyances.example')]).toEqual([false, true])
    await second.runtime.dispose()
  })
})
