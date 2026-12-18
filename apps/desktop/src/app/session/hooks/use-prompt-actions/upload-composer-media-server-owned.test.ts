// @vitest-environment jsdom
import { JSON_RPC_METHOD_NOT_FOUND, JsonRpcGatewayError } from '@hermes/shared'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { hermesApi } from '@/api/client'

import { uploadComposerAttachment } from '.'

vi.mock('@/api/client', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  hermesApi: vi.fn()
}))

vi.mock('@/hermes', () => ({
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

const SOURCE = '/Users/me/Desktop/Hogwarts3D_tanitim.mp4'
const STAGED = '/Users/me/.hermes/cache/images/clip_abc.mp4'
const UPLOADED = '/Users/me/.hermes/cache/images/dashboard_1_ab_Hogwarts3D_tanitim.mp4'
const clip = { id: `video:${SOURCE}`, kind: 'video' as const, label: 'Hogwarts3D_tanitim.mp4', path: SOURCE }

describe('uploadComposerAttachment for a clip on a server-owned composer queue', () => {
  const readFileDataUrlForAttach = vi.fn(async () => 'data:video/mp4;base64,AAAA')

  beforeEach(() => {
    vi.mocked(hermesApi).mockReset()
    vi.mocked(hermesApi).mockResolvedValue({ mime_type: 'video/mp4', path: UPLOADED } as never)
    readFileDataUrlForAttach.mockClear()
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { getStagedMediaMime: () => undefined, readFileDataUrl: vi.fn(), readFileDataUrlForAttach }
    })
  })

  afterEach(() => {
    Reflect.deleteProperty(window, 'hermesDesktop')
  })

  it('has a local gateway stage the clip from its path, never base64-uploading it (no 64 MiB cap)', async () => {
    const requestGateway = vi.fn(
      async () => ({ attached: true, kind: 'video', mime: 'video/mp4', path: STAGED }) as never
    )

    const next = await uploadComposerAttachment(clip, { remote: false, requestGateway, sessionId: 'rt-1' })

    expect(requestGateway).toHaveBeenCalledWith('media.stage', { path: SOURCE, session_id: 'rt-1' })
    expect(next).toMatchObject({ attachedSessionId: 'rt-1', mime: 'video/mp4', path: STAGED, uploadState: undefined })
    expect(hermesApi).not.toHaveBeenCalled()
    expect(readFileDataUrlForAttach).not.toHaveBeenCalled()
  })

  it('still uploads the bytes over HTTP when the gateway cannot read the path (remote)', async () => {
    const requestGateway = vi.fn()

    const next = await uploadComposerAttachment(clip, { remote: true, requestGateway, sessionId: 'rt-1' })

    expect(requestGateway).not.toHaveBeenCalled()
    expect(hermesApi).toHaveBeenCalledWith(expect.objectContaining({ method: 'POST', path: '/api/chat/media-upload' }))
    expect(next).toMatchObject({ attachedSessionId: 'rt-1', mime: 'video/mp4', path: UPLOADED })
  })

  it.each([
    [
      'the gateway may not read the path (macOS TCC)',
      new JsonRpcGatewayError('permission_denied', { data: { field: 'path', reason: 'permission_denied' } })
    ],
    [
      'the backend predates media.stage',
      new JsonRpcGatewayError('method not found: media.stage', { code: JSON_RPC_METHOD_NOT_FOUND })
    ]
  ])('falls back to the HTTP upload when %s', async (_why, error) => {
    const requestGateway = vi.fn(async () => {
      throw error
    })

    const next = await uploadComposerAttachment(clip, { remote: false, requestGateway, sessionId: 'rt-1' })

    expect(requestGateway).toHaveBeenCalledWith('media.stage', { path: SOURCE, session_id: 'rt-1' })
    expect(readFileDataUrlForAttach).toHaveBeenCalledWith(SOURCE)
    expect(hermesApi).toHaveBeenCalledWith(expect.objectContaining({ path: '/api/chat/media-upload' }))
    expect(next).toMatchObject({ mime: 'video/mp4', path: UPLOADED })
  })

  it('surfaces any other refusal instead of retrying it as an upload', async () => {
    const requestGateway = vi.fn(async () => {
      throw new JsonRpcGatewayError('invalid_params', { data: { reason: 'invalid_params' } })
    })

    await expect(uploadComposerAttachment(clip, { remote: false, requestGateway, sessionId: 'rt-1' })).rejects.toThrow(
      'invalid_params'
    )
    expect(hermesApi).not.toHaveBeenCalled()
  })

  it('names the reason a refusal carries (a clip over gateway.max_inbound_media_bytes)', async () => {
    const detail = 'clip is 167 MiB; gateway.max_inbound_media_bytes allows 128 MiB'

    const requestGateway = vi.fn(async () => {
      throw new JsonRpcGatewayError('invalid_params', { data: { detail, field: 'path', reason: 'invalid_params' } })
    })

    await expect(uploadComposerAttachment(clip, { remote: false, requestGateway, sessionId: 'rt-1' })).rejects.toThrow(
      `Could not attach Hogwarts3D_tanitim.mp4: ${detail}`
    )
    expect(hermesApi).not.toHaveBeenCalled()
  })

  it('admits a Webapp-staged clip as it is, without staging or uploading it', async () => {
    const staged = '/srv/home/images/dashboard_1_ab_clip.mp4'
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: {
        getStagedMediaMime: (path: string) => (path === staged ? 'video/mp4' : undefined),
        readFileDataUrlForAttach
      }
    })
    const requestGateway = vi.fn()

    const next = await uploadComposerAttachment(
      { id: `video:${staged}`, kind: 'video', label: 'clip.mp4', path: staged },
      { remote: false, requestGateway, sessionId: 'rt-1' }
    )

    expect(next).toMatchObject({ mime: 'video/mp4', path: staged })
    expect(requestGateway).not.toHaveBeenCalled()
    expect(hermesApi).not.toHaveBeenCalled()
  })
})
