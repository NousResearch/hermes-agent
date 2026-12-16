import { beforeEach, describe, expect, it, vi } from 'vitest'

const hermesApi = vi.fn()
const resolveSessionOwner = vi.fn()

vi.mock('@/api/client', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  capabilityScoped: (scope: { connectionId?: null | string; profile?: string }) => ({
    ...(scope.connectionId ? { connectionId: scope.connectionId } : {}),
    profile: scope.profile,
    priority: 'foreground'
  }),
  hermesApi: (request: unknown) => hermesApi(request)
}))
vi.mock('@/app/session/hooks/use-session-actions/utils', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  resolveSessionOwner: (id: null | string) => resolveSessionOwner(id)
}))

const { imagePinApiAdapter, imagePinSourcePath } = await import('./api-adapter')
const { createMaskDocument, maskReducer } = await import('@/lib/removal-mask/mask')
const { exportRemovalMask } = await import('@/lib/removal-mask/capability')
const { decodeStoredPng } = await import('@/lib/removal-mask/png')

const TARGET = { model: 'edit-1', provider: 'W30 edit fixture', provider_id: 'w30fixture' }
const SHA = 'a'.repeat(64)

describe('image pin API adapter', () => {
  beforeEach(() => {
    hermesApi.mockReset()
    resolveSessionOwner.mockReset()
  })

  it('routes target and edit to the chat owner and sends the real file path, digest and confirmed target', async () => {
    resolveSessionOwner.mockResolvedValue({ connectionId: 'box-2', profile: 'designer', targetProfile: 'art' })
    const target = { ...TARGET, recipient: { binding: 'rcpt_opaque', origin: 'https://images.example' } }
    hermesApi.mockResolvedValueOnce({ notice: 'approx', reason: null, supports_edit: true, target })

    const capability = await imagePinApiAdapter.capability({
      path: 'file:///home/u/.hermes/cache/images/a.png',
      sessionId: 's1'
    })

    expect(resolveSessionOwner).toHaveBeenCalledWith('s1')
    expect(hermesApi.mock.calls[0][0]).toMatchObject({
      connectionId: 'box-2',
      path: '/api/image-pins/target?profile=art',
      profile: 'art'
    })
    expect(capability).toMatchObject({
      kind: 'supported',
      model: 'edit-1',
      provider: 'W30 edit fixture · https://images.example'
    })

    hermesApi.mockResolvedValueOnce({ image: '/home/u/.hermes/cache/images/edit.png', notice: 'approx' })
    const result = await imagePinApiAdapter.submit({
      confirmed: capability as Extract<typeof capability, { kind: 'supported' }>,
      coordinateSpace: 'normalized',
      pins: [{ note: 'red cup', number: 2, x: 0.25, y: 0.6 }],
      sourceSha256: SHA,
      sourceUrl: 'data:image/png;base64,xx'
    })

    expect(hermesApi.mock.calls[1][0]).toMatchObject({
      body: {
        confirmed: true,
        pins: [{ note: 'red cup', x: 0.25, y: 0.6 }],
        source: { path: '/home/u/.hermes/cache/images/a.png', sha256: SHA },
        target
      },
      connectionId: 'box-2',
      method: 'POST',
      timeoutMs: 300_000,
      path: '/api/image-pins/edit?profile=art'
    })
    expect(result).toEqual({
      image: '/home/u/.hermes/cache/images/edit.png',
      notice: 'approx',
      ok: true,
      route: { connectionId: 'box-2', profile: 'art' }
    })

    // A refused edit keeps its code so the UI can drop pins / re-confirm.
    hermesApi.mockRejectedValueOnce(
      new Error('409: {"detail":{"code":"source_changed","sha256":"b","message":"changed"}}')
    )
    expect(
      await imagePinApiAdapter.submit({
        confirmed: capability as Extract<typeof capability, { kind: 'supported' }>,
        coordinateSpace: 'normalized',
        pins: [{ note: 'x', number: 1, x: 0, y: 0 }],
        sourceSha256: SHA,
        sourceUrl: ''
      })
    ).toEqual({ code: 'source_changed', error: 'changed', ok: false })
  })

  it('never calls the backend without a local file or a known owner, and reports a text-only backend', async () => {
    expect(imagePinSourcePath('https://cdn.example/x.png')).toBeNull()
    expect(imagePinSourcePath('images/x.png')).toBeNull()
    expect(await imagePinApiAdapter.capability({ path: 'https://cdn.example/x.png', sessionId: 's1' })).toEqual({
      kind: 'unsupported',
      reason: 'source-not-local'
    })

    resolveSessionOwner.mockResolvedValue(undefined)
    expect(await imagePinApiAdapter.capability({ path: '/a/x.png', sessionId: null })).toEqual({
      kind: 'unsupported',
      reason: 'no-profile'
    })
    expect(hermesApi).not.toHaveBeenCalled()

    resolveSessionOwner.mockResolvedValue('default')
    hermesApi.mockResolvedValueOnce({
      reason: 'edit_unsupported',
      supports_edit: false,
      target: { ...TARGET, model: 'txt' }
    })
    expect(await imagePinApiAdapter.capability({ path: '/a/x.png', sessionId: 's2' })).toEqual({
      kind: 'unsupported',
      model: 'txt',
      provider: 'W30 edit fixture',
      reason: 'provider-cannot-edit'
    })
    hermesApi.mockResolvedValueOnce({ reason: 'recipient_unsupported', supports_edit: false, target: TARGET })
    expect(await imagePinApiAdapter.capability({ path: '/a/x.png', sessionId: 's2' })).toMatchObject({
      kind: 'unsupported',
      reason: 'recipient-unsupported'
    })
    expect(hermesApi.mock.calls[0][0]).toMatchObject({
      path: '/api/image-pins/target?profile=default',
      profile: 'default'
    })
  })
})

describe('removal brush API contract', () => {
  beforeEach(() => {
    hermesApi.mockReset()
    resolveSessionOwner.mockReset()
    resolveSessionOwner.mockResolvedValue({ connectionId: 'box-2', profile: 'designer', targetProfile: 'art' })
  })

  it('offers the brush only on an explicit removal_mask and posts the typed /remove body on the same route', async () => {
    const source = { path: '/home/u/.hermes/cache/images/a.png', sessionId: 's1' }

    for (const removal_mask of [null, undefined, { format: 'luma-white' }]) {
      hermesApi.mockResolvedValueOnce({ reason: null, removal_mask, supports_edit: true, target: TARGET })
      expect(await imagePinApiAdapter.capability(source)).toMatchObject({ kind: 'supported', removalMask: null })
    }

    hermesApi.mockReset()
    hermesApi.mockResolvedValueOnce({
      reason: null,
      removal_mask: { format: 'alpha-transparent', max_pixels: 16_000_000 },
      supports_edit: true,
      target: TARGET
    })
    const capability = await imagePinApiAdapter.capability(source)
    expect(capability).toMatchObject({ removalMask: { format: 'alpha-transparent', maxPixels: 16_000_000 } })

    const doc = [
      { mode: 'add' as const, point: { x: 1, y: 1 }, radius: 1, type: 'begin' as const },
      { type: 'commit' as const }
    ].reduce(maskReducer, createMaskDocument({ height: 3, width: 5 }, 1))
    const mask = exportRemovalMask(doc, 'alpha-transparent')

    hermesApi.mockResolvedValueOnce({ image: '/home/u/.hermes/cache/images/removed.png', target: TARGET })
    const result = await imagePinApiAdapter.submitRemoval!({
      confirmed: capability as Extract<typeof capability, { kind: 'supported' }>,
      mask,
      sourceSha256: SHA
    })

    expect(result).toMatchObject({ image: '/home/u/.hermes/cache/images/removed.png', ok: true })
    const call = hermesApi.mock.calls[1][0]
    expect(call).toMatchObject({ connectionId: 'box-2', method: 'POST', path: '/api/image-pins/remove?profile=art' })
    expect(Object.keys(call.body).sort()).toEqual(
      ['confirmed', 'height', 'mask_format', 'mask_png_base64', 'source', 'space', 'target', 'width'].sort()
    )
    expect(call.body).toMatchObject({
      confirmed: true,
      height: 3,
      mask_format: 'alpha-transparent',
      source: { path: '/home/u/.hermes/cache/images/a.png', sha256: SHA },
      space: 'original',
      target: TARGET,
      width: 5
    })
    // The base64 is the exact lossless PNG: same bytes, same pixels.
    const png = Uint8Array.from(atob(call.body.mask_png_base64), c => c.charCodeAt(0))
    expect(Array.from(png)).toEqual(Array.from(mask.png))
    expect(decodeStoredPng(png)).toMatchObject({ channels: 4, height: 3, width: 5 })
  })

  it('reports the backend refusal and never retries through /edit', async () => {
    hermesApi.mockResolvedValueOnce({
      removal_mask: { format: 'alpha-transparent' },
      supports_edit: true,
      target: TARGET
    })
    const capability = await imagePinApiAdapter.capability({
      path: '/home/u/.hermes/cache/images/a.png',
      sessionId: 's1'
    })
    hermesApi.mockRejectedValueOnce(new Error('409: {"detail":{"code":"source_changed","message":"file changed"}}'))
    const doc = createMaskDocument({ height: 2, width: 2 }, 1)
    const result = await imagePinApiAdapter.submitRemoval!({
      confirmed: capability as Extract<typeof capability, { kind: 'supported' }>,
      mask: exportRemovalMask(doc, 'alpha-transparent'),
      sourceSha256: SHA
    })

    expect(result).toEqual({ code: 'source_changed', error: 'file changed', ok: false })
    expect(hermesApi).toHaveBeenCalledTimes(2)
    expect(hermesApi.mock.calls[1][0].path).toBe('/api/image-pins/remove?profile=art')
  })
})
