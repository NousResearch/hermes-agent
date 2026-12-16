// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection, setApiRequestLocalMode } from '@/api/client'

// Real client routing (capabilityScoped / hermesApi / ambient connection tag); only the
// session-owner lookup and the IPC transport are synthetic.
const resolveSessionOwner = vi.fn()

vi.mock('@/app/session/hooks/use-session-actions/utils', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  resolveSessionOwner: (id: null | string) => resolveSessionOwner(id)
}))

const { imagePinApiAdapter, imagePinResultSrc } = await import('./api-adapter')
const { resolveImagePinDraftOwner } = await import('./draft-owner')

const TARGET = { model: 'edit-1', provider: 'W30 edit fixture', provider_id: 'w30fixture' }
const SOURCE = '/home/u/.hermes/cache/images/a.png'
const EDITED = '/home/u/.hermes/cache/images/edit.png'

type Sent = { connectionId?: string; method?: string; path: string; profile?: string }

const sent: Sent[] = []
const transport = vi.fn(async (request: Sent) => {
  sent.push(request)

  if (request.path.startsWith('/api/image-pins/target')) {
    return { reason: null, supports_edit: true, target: TARGET }
  }

  if (request.path.startsWith('/api/image-pins/edit')) {
    return { image: EDITED }
  }

  return { dataUrl: `data:image/png;base64,${request.connectionId ?? 'ambient'}` }
})

function machine(connectionId: null | string) {
  setApiRequestConnection(connectionId)
  setApiRequestLocalMode(connectionId === null)
}

async function confirm(sessionId: string) {
  const capability = await imagePinApiAdapter.capability({ path: SOURCE, sessionId })
  expect(capability.kind).toBe('supported')

  return capability as Extract<typeof capability, { kind: 'supported' }>
}

const submit = (confirmed: Awaited<ReturnType<typeof confirm>>) =>
  imagePinApiAdapter.submit({
    confirmed,
    coordinateSpace: 'normalized',
    pins: [{ note: 'red cup', number: 1, x: 0.5, y: 0.5 }],
    sourceSha256: 'a'.repeat(64),
    sourceUrl: ''
  })

describe('image pin owner stability across a machine switch', () => {
  beforeEach(() => {
    sent.length = 0
    transport.mockClear()
    resolveSessionOwner.mockReset()
    ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = { api: transport }
  })

  afterEach(() => {
    machine(null)
    setApiRequestLocalMode(false)
  })

  it('refuses a bare owner for the edit route and the draft when the machine changes during owner lookup', async () => {
    machine('box-1')
    resolveSessionOwner.mockResolvedValue('default')
    const pending = imagePinApiAdapter.capability({ path: SOURCE, sessionId: 'bare' })
    const pendingDraft = resolveImagePinDraftOwner({ path: SOURCE, sessionId: 'bare' })
    machine('box-2')
    expect(await pending).toMatchObject({ kind: 'unsupported' })
    expect(await pendingDraft).toBeNull()
    expect(sent).toEqual([])
  })

  it('keeps an untagged local chat untagged, and refuses submit and preview once another machine is active', async () => {
    machine(null)
    resolveSessionOwner.mockResolvedValue('default')

    const confirmed = await confirm('local-1')
    expect(sent[0]).toMatchObject({ path: '/api/image-pins/target?profile=default', profile: 'default' })
    expect(sent[0].connectionId).toBeUndefined()

    machine('box-2') // same profile name exists on box-2

    expect(await submit(confirmed)).toMatchObject({ code: 'stale_target', ok: false })
    await expect(imagePinResultSrc(EDITED, confirmed.route)).rejects.toThrow()
    expect(sent).toHaveLength(1)

    machine(null) // back on this device: still the same chat owner, unchanged default local
    const result = await submit(confirmed)
    expect(result).toMatchObject({ image: EDITED, ok: true })
    expect(sent[1]).toMatchObject({ method: 'POST', path: '/api/image-pins/edit?profile=default' })
    expect(sent[1].connectionId).toBeUndefined()
    expect(await imagePinResultSrc(EDITED, result.ok ? result.route : undefined)).toBe('data:image/png;base64,ambient')
  })

  it('binds an untagged chat resolved on a registry machine to that machine for submit and preview', async () => {
    machine('box-1')
    resolveSessionOwner.mockResolvedValue('default')

    const confirmed = await confirm('remote-1')
    machine(null)
    const result = await submit(confirmed)
    const preview = await imagePinResultSrc(EDITED, result.ok ? result.route : undefined)

    expect(sent.map(request => request.connectionId)).toEqual(['box-1', 'box-1', 'box-1'])
    expect(preview).toBe('data:image/png;base64,box-1')
  })

  it('routes a tagged remote chat with the same profile name to its owner regardless of the active machine', async () => {
    machine(null)
    resolveSessionOwner.mockResolvedValue({ connectionId: 'box-2', profile: 'default' })

    const confirmed = await confirm('remote-2')
    machine('box-3')
    const result = await submit(confirmed)
    await imagePinResultSrc(EDITED, result.ok ? result.route : undefined)

    expect(sent.map(request => [request.connectionId, request.profile])).toEqual([
      ['box-2', 'default'],
      ['box-2', 'default'],
      ['box-2', 'default']
    ])
  })
})
