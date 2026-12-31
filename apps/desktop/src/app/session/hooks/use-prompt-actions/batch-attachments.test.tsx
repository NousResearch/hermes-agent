import { cleanup } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $composerAttachments, type ComposerAttachment } from '@/store/composer'
import { $connection, $currentCwd } from '@/store/session'

import { actRender, Harness, type HarnessHandle, RUNTIME_SESSION_ID } from './index-test-utils'
import { clearSingleFlightSessionResumeState } from './single-flight-resume'

// This suite exercises the real staging loop and the wire payload for a batch
// attachment send. Only the Electron/HTTP edges are substituted, matching the
// sibling usePromptActions suites.
vi.mock('@/hermes', () => ({
  getLatestSessionMessages: vi.fn(async () => ({ messages: [], session_id: 'session' })),
  getProfiles: vi.fn(async () => ({ profiles: [] })),
  getSession: vi.fn(),
  PROMPT_SUBMIT_REQUEST_TIMEOUT_MS: 1_800_000,
  setApiRequestProfile: vi.fn(),
  transcribeAudio: vi.fn()
}))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  requestGatewayForAgent: vi.fn()
}))

beforeEach(() => {
  clearSingleFlightSessionResumeState()
  window.localStorage.removeItem('hermes.desktop.composerQueue.v1')
})

describe('usePromptActions batch attachment submit (HADESK-593)', () => {
  beforeEach(() => {
    $composerAttachments.set([])
    $connection.set(null)
    $currentCwd.set('')
  })

  afterEach(() => {
    cleanup()
    $composerAttachments.set([])
    $connection.set(null)
    $currentCwd.set('')
    Reflect.deleteProperty(window, 'hermesDesktop')
    vi.restoreAllMocks()
  })

  it('stages every image and every file in one send and submits them once', async () => {
    $connection.set({ mode: 'local' } as never)
    $currentCwd.set('/root')

    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      writable: true,
      value: {
        readFileDataUrl: vi.fn(async (path: string) =>
          path.endsWith('.txt')
            ? 'data:text/plain;base64,aGVsbG8='
            : 'data:image/png;base64,iVBORw0KGgo='
        )
      }
    })

    const calls: { method: string; params?: Record<string, unknown> }[] = []
    const requestGateway = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      calls.push({ method, params })

      if (method === 'image.attach_bytes') {
        return { attached: true, path: `/root/.hermes/images/${String(params?.filename)}` } as never
      }

      if (method === 'image.attach') {
        return { attached: true, path: String(params?.path) } as never
      }

      if (method === 'file.attach') {
        return {
          attached: true,
          path: `/root/.hermes/attachments/${String(params?.name)}`,
          ref_text: `@file:.hermes/attachments/${String(params?.name)}`,
          uploaded: true
        } as never
      }

      return {} as never
    })

    let handle: HarnessHandle | null = null
    await actRender(
      <Harness onReady={h => (handle = h)} refreshSessions={async () => undefined} requestGateway={requestGateway} />
    )

    // Two cross-filesystem (Windows host -> POSIX backend) images stage bytes
    // via image.attach_bytes; the third resolves locally via image.attach.
    const images: ComposerAttachment[] = [
      { id: 'image:one.png', kind: 'image', label: 'one.png', path: 'C:\\Users\\alice\\Pictures\\one.png' },
      { id: 'image:two.png', kind: 'image', label: 'two.png', path: 'C:\\Users\\alice\\Pictures\\two.png' },
      { id: 'image:three.png', kind: 'image', label: 'three.png', path: '/root/pictures/three.png' }
    ]
    const files: ComposerAttachment[] = ['notes.txt', 'report.pdf'].map(name => ({
      id: `file:${name}`,
      kind: 'file',
      label: name,
      path: `/tmp/${name}`
    }))

    expect(await handle!.submitText('compare the batch', { attachments: [...images, ...files] })).toBe(true)

    expect(calls.map(call => call.method)).toEqual([
      'image.attach_bytes',
      'image.attach_bytes',
      'image.attach',
      'file.attach',
      'file.attach',
      'prompt.submit'
    ])
    expect(calls.filter(call => call.method === 'image.attach_bytes')).toHaveLength(2)
    expect(calls.filter(call => call.method === 'file.attach')).toHaveLength(2)

    const submit = calls.at(-1)?.params
    expect(submit?.text).toContain('@file:.hermes/attachments/notes.txt')
    expect(submit?.text).toContain('@file:.hermes/attachments/report.pdf')
    // Legacy images ride agent.pending_images, never the canonical batch field.
    expect(submit?.attachments).toBeUndefined()
  })

  it('sends images alone with empty text (#82847)', async () => {
    $connection.set({ mode: 'local' } as never)
    const calls: { method: string; params?: Record<string, unknown> }[] = []

    const requestGateway = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      calls.push({ method, params })

      return (method === 'image.attach' ? { attached: true, path: params?.path } : {}) as never
    })

    let handle: HarnessHandle | null = null
    await actRender(
      <Harness onReady={h => (handle = h)} refreshSessions={async () => undefined} requestGateway={requestGateway} />
    )
    const image: ComposerAttachment = { id: 'image:a.png', kind: 'image', label: 'a.png', path: '/root/pictures/a.png' }

    expect(await handle!.submitText('', { attachments: [image] })).toBe(true)
    expect(calls.find(call => call.method === 'prompt.submit')?.params?.text).toBe('')
  })

  it('sends every pre-staged image in one canonical attachments[] batch', async () => {
    $connection.set({ mode: 'local' } as never)
    $currentCwd.set('/root')

    const requestGateway = vi.fn(async () => ({}) as never)
    let handle: HarnessHandle | null = null
    await actRender(
      <Harness onReady={h => (handle = h)} refreshSessions={async () => undefined} requestGateway={requestGateway} />
    )

    const images: ComposerAttachment[] = ['one.png', 'two.png', 'three.png'].map((name, index) => ({
      attachedSessionId: RUNTIME_SESSION_ID,
      id: `image:${name}`,
      kind: 'image',
      label: name,
      mime: 'image/png',
      path: `/root/.hermes/cache/images/${index + 1}-${name}`
    }))

    expect(await handle!.submitText('describe all three', { attachments: images })).toBe(true)
    expect(requestGateway).toHaveBeenCalledTimes(1)
    expect(requestGateway).toHaveBeenCalledWith(
      'prompt.submit',
      expect.objectContaining({
        attachments: [
          { path: '/root/.hermes/cache/images/1-one.png', mime: 'image/png' },
          { path: '/root/.hermes/cache/images/2-two.png', mime: 'image/png' },
          { path: '/root/.hermes/cache/images/3-three.png', mime: 'image/png' }
        ],
        text: 'describe all three'
      }),
      expect.anything()
    )
  })
})
