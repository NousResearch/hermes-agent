// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { uploadComposerAttachment } from '.'

vi.mock('@/hermes', () => ({
  attachRequestTimeoutMs: (chars: number) => Math.min(300_000, Math.max(30_000, Math.ceil(chars / 30_000) * 1_000 + 15_000)),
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

vi.mock('@/store/composer-queue', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  serverOwnsComposerQueue: () => true
}))

describe('uploadComposerAttachment for a Webapp clip already staged on the server', () => {
  afterEach(() => {
    Reflect.deleteProperty(window, 'hermesDesktop')
  })

  it('admits the staged clip by path and MIME without reading it back (the 16 MiB file read)', async () => {
    const readFileDataUrl = vi.fn()
    const readFileDataUrlForAttach = vi.fn()
    const staged = '/srv/home/images/dashboard_1_ab_clip.mp4'

    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: {
        getStagedMediaMime: (path: string) => (path === staged ? 'video/mp4' : undefined),
        readFileDataUrl,
        readFileDataUrlForAttach
      }
    })

    const requestGateway = vi.fn()

    const next = await uploadComposerAttachment(
      { id: `video:${staged}`, kind: 'video', label: 'clip.mp4', path: staged },
      { remote: false, requestGateway, sessionId: 'rt-1' }
    )

    expect(next).toMatchObject({ attachedSessionId: 'rt-1', mime: 'video/mp4', path: staged })
    expect(readFileDataUrl).not.toHaveBeenCalled()
    expect(readFileDataUrlForAttach).not.toHaveBeenCalled()
    expect(requestGateway).not.toHaveBeenCalled()
  })
})
