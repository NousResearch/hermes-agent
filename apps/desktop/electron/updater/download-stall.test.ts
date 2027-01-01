import { createHash } from 'node:crypto'
import { EventEmitter } from 'node:events'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { mkdtemp, readFile, rm } from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'

import { ElectronHttpExecutor } from 'electron-updater/out/electronHttpExecutor'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { createAppImageStrategy } from './appimage-client'
import { downloadPinnedArtifact } from './artifact'
import { createMacStrategy } from './mac-client'

vi.mock('electron', () => ({ app: {}, autoUpdater: {} }))

const SLOW_STEP_MS = 100_000
const STALL_MS = 120_000

const deps = { appVersion: '1.0.0', channel: 'stable', feedBaseUrl: '', light: true, log: vi.fn() } as never

beforeEach(() => {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
})

afterEach(() => {
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

it.each([
  ['macOS', (updater: never) => createMacStrategy(deps, updater)],
  ['AppImage', (updater: never) => createAppImageStrategy(deps, '/apps/Hermes.AppImage', 'x64', updater)]
])('the %s updater waits out a slow download and fails one that stopped', (_name, createStrategy) => {
  const resources = mkdtempSync(path.join(os.tmpdir(), 'hermes-updater-'))
  writeFileSync(path.join(resources, 'app-update.yml'), 'provider: generic\nurl: https://updates.example/\n')
  Object.defineProperty(process, 'resourcesPath', { value: resources, configurable: true })
  const httpExecutor = new ElectronHttpExecutor()
  const request = Object.assign(new EventEmitter(), { abort: vi.fn() })
  const response = new EventEmitter()
  const failed = vi.fn()

  createStrategy(Object.assign(new EventEmitter(), { httpExecutor }) as never)
  rmSync(resources, { recursive: true })
  httpExecutor.addErrorAndTimeoutHandlers(request as never, failed)
  request.emit('close')
  request.emit('response', response)

  for (let step = 0; step < 20; step++) {
    vi.advanceTimersByTime(SLOW_STEP_MS)
    response.emit('data', Buffer.of(1))
  }

  expect(failed).not.toHaveBeenCalled()
  vi.advanceTimersByTime(STALL_MS)
  expect(failed).toHaveBeenCalledOnce()
  expect(request.abort).toHaveBeenCalledOnce()
})

it('a pinned Windows package may take longer than ten minutes, but not stop', async () => {
  const directory = await mkdtemp(path.join(os.tmpdir(), 'hermes-slow-artifact-'))
  const bytes = Buffer.from('slow but steady')
  const sha256 = createHash('sha256').update(bytes).digest('hex')
  const artifact = { url: 'https://updates.example/a.msix', sha256, size: bytes.length, format: 'msix' as const }
  let sent = 0
  let stopsAfter = Infinity

  vi.stubGlobal('fetch', async (_url: string, { signal }: { signal: AbortSignal }) => {
    sent = 0

    const body = new ReadableStream<Uint8Array>({
      start: controller => signal.addEventListener('abort', () => controller.error(signal.reason)),
      pull: async controller => {
        await vi.advanceTimersByTimeAsync(sent < stopsAfter ? SLOW_STEP_MS : STALL_MS)

        if (sent >= stopsAfter) {
          return
        }

        controller.enqueue(bytes.subarray(sent, ++sent))

        if (sent === bytes.length) {
          controller.close()
        }
      }
    })

    return new Response(body)
  })

  try {
    expect(await readFile(await downloadPinnedArtifact(directory, artifact))).toEqual(bytes)
    await rm(path.join(directory, 'destination.msix'))
    stopsAfter = 3
    await expect(downloadPinnedArtifact(directory, artifact)).rejects.toThrow('nothing arrived for 120 seconds')
  } finally {
    await rm(directory, { recursive: true, force: true })
  }
})
