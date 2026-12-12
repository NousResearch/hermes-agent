// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, type Mock, vi } from 'vitest'

import { setApiRequestConnection, setApiRequestLocalMode, setApiRequestProfile } from '@/api/client'

import {
  __resetLinearIssuePreviewCache,
  isRestatedLinearIssueLabel,
  linearIssueKey,
  loadLinearIssuePreview,
  parseLinearIssueUrl,
  peekLinearIssuePreview,
  resetLinearIssuePreviews
} from './linear-issue-links'

const PREVIEW = {
  assignee: 'Mark',
  bodyExcerpt: 'Shorten Linear issue links in chat and show a hover card…',
  identifier: 'HADESK-455',
  labels: [{ color: '#5e6ad2', name: 'desktop' }],
  priority: 2,
  priorityLabel: 'High',
  projectName: 'Desktop polish',
  stateColor: '#f2c94c',
  stateName: 'In Progress',
  stateType: 'started',
  teamKey: 'HADESK',
  teamName: 'Hermes Desktop',
  title: 'Linear issue link previews',
  updatedAt: '2026-12-05T08:00:44Z',
  url: 'https://linear.app/hermes/issue/HADESK-455/linear-issue-link-previews',
  workspace: 'hermes'
}

describe('parseLinearIssueUrl', () => {
  it.each([
    ['https://linear.app/hermes/issue/HADESK-455', '', ''],
    ['https://linear.app/hermes/issue/HADESK-455/', '', ''],
    ['https://linear.app/hermes/issue/HADESK-455/linear-issue-link-previews', 'linear-issue-link-previews', ''],
    ['https://linear.app/hermes/issue/HADESK-455/link-previews#comment-3f2a9c1e', 'link-previews', 'comment-3f2a9c1e'],
    ['https://linear.app/hermes/issue/HADESK-455?view=board', '', ''],
    ['https://linear.app/Hermes/issue/hadesk-455', '', ''],
    ['http://www.linear.app/hermes/issue/HADESK-455', '', '']
  ])('parses %s', (href, slug, fragment) => {
    expect(parseLinearIssueUrl(href)).toEqual({ fragment, identifier: 'HADESK-455', slug, workspace: 'hermes' })
  })

  it.each([
    'https://linear.app/hermes/project/desktop-polish',
    'https://linear.app/hermes/issue/HADESK-0',
    'https://linear.app/hermes/issue/HADESK-012',
    'https://linear.app/hermes/issue/455',
    'https://linear.app/hermes/issue/1ABC-4',
    'https://linear.app/hermes/issue/TOOLONGTEAMK-4',
    'https://linear.app/-hermes/issue/HADESK-455',
    'https://linear.app/her.mes/issue/HADESK-455',
    'https://linear.app/hermes/issue/HADESK-455/slug/extra',
    'https://linear.app.evil.example/hermes/issue/HADESK-455',
    'https://app.linear.app/hermes/issue/HADESK-455',
    'https://user:pw@linear.app/hermes/issue/HADESK-455',
    'https://linear.app:8443/hermes/issue/HADESK-455',
    'ftp://linear.app/hermes/issue/HADESK-455',
    'linear.app/hermes/issue/HADESK-455',
    '',
    null
  ])('rejects %s', href => {
    expect(parseLinearIssueUrl(href)).toBeNull()
  })
})

describe('isRestatedLinearIssueLabel', () => {
  const ref = parseLinearIssueUrl('https://linear.app/hermes/issue/HADESK-455/link-previews')!

  it.each([
    '',
    'https://linear.app/hermes/issue/HADESK-455',
    'https://linear.app/hermes/issue/HADESK-455/link-previews#comment-1',
    'linear.app/Hermes/issue/hadesk-455',
    'HADESK-455',
    'hadesk-455'
  ])('shortens %j', label => {
    expect(isRestatedLinearIssueLabel(label, ref)).toBe(true)
  })

  it.each([
    'the link preview ticket',
    'comment on HADESK-455',
    'HADESK-4550',
    'HADESK-456',
    'https://linear.app/other/issue/HADESK-455',
    'https://linear.app/hermes/issue/HADESK-456'
  ])('keeps %j', label => {
    expect(isRestatedLinearIssueLabel(label, ref)).toBe(false)
  })
})

describe('loadLinearIssuePreview', () => {
  const ref = { identifier: 'HADESK-455', workspace: 'hermes' }
  let api: Mock

  beforeEach(() => {
    setApiRequestLocalMode(false)
    setApiRequestConnection(null)
    setApiRequestProfile(null)
    __resetLinearIssuePreviewCache()
    api = vi.fn()
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api }, writable: true })
  })

  afterEach(() => {
    setApiRequestLocalMode(false)
    setApiRequestConnection(null)
    setApiRequestProfile(null)
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: undefined, writable: true })
    vi.useRealTimers()
  })

  it('asks the backend once for concurrent lookups and caches the answer', async () => {
    const answer = Promise.withResolvers<typeof PREVIEW>()
    api.mockReturnValueOnce(answer.promise)

    const a = loadLinearIssuePreview(ref)
    const b = loadLinearIssuePreview({ identifier: 'hadesk-455', workspace: 'Hermes' })

    answer.resolve(PREVIEW)
    expect(await a).toEqual({ data: PREVIEW, status: 'ready' })
    expect(await b).toEqual({ data: PREVIEW, status: 'ready' })
    expect(await loadLinearIssuePreview(ref)).toEqual({ data: PREVIEW, status: 'ready' })
    expect(api).toHaveBeenCalledTimes(1)
    expect(api.mock.calls[0][0].path).toBe('/api/linear/issue?identifier=HADESK-455&workspace=hermes')
    expect(api.mock.calls[0][0]).toMatchObject({ passive: true, timeoutMs: 15_000 })
    expect(peekLinearIssuePreview(ref)).toEqual({ data: PREVIEW, status: 'ready' })
  })

  it('fills fields a partial answer leaves out', async () => {
    api.mockResolvedValueOnce({ identifier: 'HADESK-455', stateType: 'backlog', title: 'Bare' })

    expect(await loadLinearIssuePreview(ref)).toMatchObject({
      data: { assignee: '', labels: [], priority: 0, projectName: '', stateName: '', title: 'Bare' },
      status: 'ready'
    })
  })

  it('degrades to an error entry when the endpoint is missing or fails, and retries after the TTL', async () => {
    vi.useFakeTimers()
    api.mockRejectedValueOnce(new Error('404 Not Found'))

    expect(await loadLinearIssuePreview(ref)).toEqual({ retryable: false, status: 'error' })
    expect(await loadLinearIssuePreview(ref)).toEqual({ retryable: false, status: 'error' })
    expect(api).toHaveBeenCalledTimes(1)

    vi.advanceTimersByTime(2 * 60_000 + 1)
    api.mockResolvedValueOnce(PREVIEW)
    expect(await loadLinearIssuePreview(ref)).toEqual({ data: PREVIEW, status: 'ready' })
  })

  it.each(['502 Linear is unavailable', '429: Linear rate limit reached', 'Failed to fetch', 'timed out'])(
    'marks a transient failure (%s) retryable',
    async failure => {
      api.mockRejectedValueOnce(new Error(failure))
      expect(await loadLinearIssuePreview(ref)).toEqual({ retryable: true, status: 'error' })
    }
  )

  it.each(['404: issue not found or not accessible', '403 Forbidden', '401: Unauthorized', '400 Bad Request'])(
    'marks a verdict on the issue (%s) not retryable',
    async failure => {
      api.mockRejectedValueOnce(new Error(failure))
      expect(await loadLinearIssuePreview(ref)).toEqual({ retryable: false, status: 'error' })
    }
  )

  it.each([{ detail: 'nope' }, { ...PREVIEW, stateType: 'archived' }, { ...PREVIEW, title: 7 }])(
    'treats a malformed answer as unavailable',
    async answer => {
      api.mockResolvedValueOnce(answer)
      expect(await loadLinearIssuePreview(ref)).toEqual({ retryable: false, status: 'error' })
    }
  )

  it('keeps the last good data when a refresh fails transiently, drops it on not found', async () => {
    vi.useFakeTimers()
    api.mockResolvedValueOnce(PREVIEW)
    expect((await loadLinearIssuePreview(ref)).status).toBe('ready')

    vi.advanceTimersByTime(5 * 60_000 + 1)
    api.mockRejectedValueOnce(new Error('offline'))
    expect(await loadLinearIssuePreview(ref)).toMatchObject({ data: { stateType: 'started' }, status: 'ready' })

    vi.advanceTimersByTime(5 * 60_000 + 1)
    api.mockRejectedValueOnce(new Error('404: issue not found'))
    expect(await loadLinearIssuePreview(ref)).toEqual({ retryable: false, status: 'error' })
  })

  it('keeps a settled (done or canceled) issue fresh longer than an active one', async () => {
    vi.useFakeTimers()
    api.mockResolvedValue({ ...PREVIEW, stateType: 'completed' })
    await loadLinearIssuePreview(ref)

    vi.advanceTimersByTime(5 * 60_000 + 1)
    await loadLinearIssuePreview(ref)
    expect(api).toHaveBeenCalledTimes(1)

    vi.advanceTimersByTime(25 * 60_000)
    await loadLinearIssuePreview(ref)
    expect(api).toHaveBeenCalledTimes(2)
  })

  it("asks another gateway or profile anew instead of reusing the first owner's cached error", async () => {
    const withoutAccess = { connectionId: null, identity: 'local', profile: null }
    const withAccess = { connectionId: 'remote-1', identity: 'remote-1', profile: 'work' }
    api.mockRejectedValueOnce(new Error('404 Not Found')).mockResolvedValueOnce(PREVIEW)

    expect(await loadLinearIssuePreview(ref, withoutAccess)).toEqual({ retryable: false, status: 'error' })
    expect(await loadLinearIssuePreview(ref, withAccess)).toEqual({ data: PREVIEW, status: 'ready' })
    expect(api).toHaveBeenCalledTimes(2)
    expect(api.mock.calls[1][0]).toMatchObject({ connectionId: 'remote-1', profile: 'work' })
  })

  it('sends the lookup to the current connection and profile and keys it by them', async () => {
    setApiRequestConnection('remote-1')
    setApiRequestProfile('work')

    api.mockResolvedValueOnce(PREVIEW)
    expect(await loadLinearIssuePreview(ref)).toEqual({ data: PREVIEW, status: 'ready' })
    expect(api.mock.calls[0][0]).toMatchObject({ connectionId: 'remote-1', passive: true, profile: 'work' })

    setApiRequestProfile('other')
    expect(peekLinearIssuePreview(ref)).toEqual({ status: 'loading' })
  })

  it('keeps at most four lookups in flight and drains the rest in order', async () => {
    const pending: Array<{ path: string; resolve: (value: unknown) => void }> = []
    let inFlight = 0
    let peak = 0

    api.mockImplementation(({ path }: { path: string }) => {
      inFlight += 1
      peak = Math.max(peak, inFlight)

      return new Promise(resolve => {
        pending.push({
          path,
          resolve: value => {
            inFlight -= 1
            resolve(value)
          }
        })
      })
    })

    const ids = Array.from({ length: 8 }, (_, i) => `HADESK-${i + 1}`)
    const lookups = ids.map(identifier => loadLinearIssuePreview({ identifier, workspace: 'hermes' }))
    const flush = () => new Promise(resolve => setTimeout(resolve, 0))

    await flush()
    expect(api).toHaveBeenCalledTimes(4)

    while (pending.length) {
      const next = pending.shift()!
      next.resolve({ ...PREVIEW, identifier: /identifier=([^&]+)/.exec(next.path)![1] })
      await flush()
      expect(inFlight).toBeLessThanOrEqual(4)
    }

    const entries = await Promise.all(lookups)
    expect(peak).toBe(4)
    expect(api.mock.calls.map(([request]) => /identifier=([^&]+)/.exec(request.path)![1])).toEqual(ids)
    expect(entries.every(entry => entry.status === 'ready')).toBe(true)
  })

  it('resetLinearIssuePreviews forgets every cached preview', async () => {
    api.mockResolvedValueOnce(PREVIEW)
    expect((await loadLinearIssuePreview(ref)).status).toBe('ready')
    resetLinearIssuePreviews()
    expect(peekLinearIssuePreview(ref)).toEqual({ status: 'loading' })
  })

  it('drops queued untagged lookups on gateway switch so they never hit the new gateway', async () => {
    setApiRequestProfile('default')

    const resolvers: Array<() => void> = []
    api.mockImplementation(() => new Promise(resolve => resolvers.push(() => resolve(PREVIEW))))

    const ids = Array.from({ length: 6 }, (_, i) => `HADESK-${i + 1}`)
    const lookups = ids.map(identifier => loadLinearIssuePreview({ identifier, workspace: 'hermes' }).catch(() => null))
    const flush = () => new Promise(resolve => setTimeout(resolve, 0))

    await flush()
    expect(api).toHaveBeenCalledTimes(4)

    setApiRequestConnection('gw-new')
    resetLinearIssuePreviews()

    while (resolvers.length) {
      resolvers.shift()!()
      await flush()
    }

    await Promise.all(lookups)
    expect(api).toHaveBeenCalledTimes(4)
  })

  it('does not call anything without a bridge', async () => {
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: undefined, writable: true })
    expect(await loadLinearIssuePreview(ref)).toEqual({ retryable: false, status: 'error' })
  })

  it('keys workspace case-insensitively and identifier upper-cased', () => {
    expect(linearIssueKey({ identifier: 'hadesk-1', workspace: 'Hermes' })).toBe('hermes/HADESK-1')
  })
})
