// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, type Mock, vi } from 'vitest'

import { setApiRequestConnection, setApiRequestLocalMode, setApiRequestProfile } from '@/api/client'

import {
  __resetGithubPrPreviewCache,
  githubPrKey,
  githubPrOwnerFor,
  isRestatedPrLabel,
  loadGithubPrPreview,
  parseGithubPrUrl,
  peekGithubPrPreview,
  resetGithubPrPreviews
} from './github-pr-links'

const PREVIEW = {
  additions: 660,
  author: 'unsupportedpastels',
  baseRef: 'main',
  bodyExcerpt: 'When the web dashboard relays…',
  changedFiles: 6,
  deletions: 45,
  draft: false,
  headRef: 'fix/relayed-cron-run-now-and-docker-docs',
  isPrivate: false,
  merged: true,
  number: 164443,
  owner: 'NousResearch',
  repo: 'hermes-agent',
  state: 'merged',
  title: 'fix(serve): ensure profile gateway on relayed cron Run now',
  updatedAt: '2026-12-05T08:00:44Z',
  url: 'https://github.com/NousResearch/hermes-agent/pull/164443'
}

describe('parseGithubPrUrl', () => {
  it.each([
    ['https://github.com/NousResearch/hermes-agent/pull/164443', '', ''],
    ['https://github.com/NousResearch/hermes-agent/pull/164443/', '', ''],
    ['https://github.com/NousResearch/hermes-agent/pull/164443/files', 'files', ''],
    ['https://github.com/NousResearch/hermes-agent/pull/164443/commits', 'commits', ''],
    ['https://github.com/NousResearch/hermes-agent/pull/164443/checks', 'checks', ''],
    ['https://github.com/NousResearch/hermes-agent/pull/164443#discussion_r4809715896', '', 'discussion_r4809715896'],
    ['https://github.com/NousResearch/hermes-agent/pull/164443#pullrequestreview-123', '', 'pullrequestreview-123'],
    ['https://github.com/NousResearch/hermes-agent/pull/164443/files#issuecomment-9', 'files', 'issuecomment-9'],
    ['https://www.github.com/NousResearch/hermes-agent/pull/164443?w=1', '', '']
  ])('parses %s', (href, subpath, fragment) => {
    expect(parseGithubPrUrl(href)).toEqual({
      fragment,
      number: 164443,
      owner: 'NousResearch',
      repo: 'hermes-agent',
      subpath
    })
  })

  it.each([
    'https://github.com/NousResearch/hermes-agent/issues/1',
    'https://github.com/NousResearch/hermes-agent/pulls',
    'https://github.com/NousResearch/hermes-agent/pull/0',
    'https://github.com/NousResearch/hermes-agent/pull/012',
    'https://github.com/NousResearch/hermes-agent/pull/abc',
    'https://github.com/-bad/hermes-agent/pull/1',
    'https://gist.github.com/NousResearch/hermes-agent/pull/1',
    'https://github.com.evil.example/NousResearch/hermes-agent/pull/1',
    'https://user:pw@github.com/NousResearch/hermes-agent/pull/1',
    'https://github.com:8443/NousResearch/hermes-agent/pull/1',
    'ftp://github.com/NousResearch/hermes-agent/pull/1',
    'github.com/NousResearch/hermes-agent/pull/1',
    '',
    null
  ])('rejects %s', href => {
    expect(parseGithubPrUrl(href)).toBeNull()
  })
})

describe('isRestatedPrLabel', () => {
  const ref = parseGithubPrUrl('https://github.com/NousResearch/hermes-agent/pull/164443')!

  it.each([
    '',
    'https://github.com/NousResearch/hermes-agent/pull/164443',
    'github.com/NousResearch/hermes-agent/pull/164443/files',
    '#164443',
    'PR #164443',
    'pr#164443'
  ])('shortens %j', label => {
    expect(isRestatedPrLabel(label, ref)).toBe(true)
  })

  // `owner/repo#N` tells apart PRs of different repositories in one message, so it stays.
  it.each([
    'discussion_r4809715896',
    'my fix',
    'other/repo#164443',
    'NousResearch/hermes-agent#164443',
    'nousresearch/Hermes-Agent#164443',
    '#12',
    'PR #1644430'
  ])('keeps %j', label => {
    expect(isRestatedPrLabel(label, ref)).toBe(false)
  })

  it("keeps an explicit other/repo#N label on that repository's own link", () => {
    const other = parseGithubPrUrl('https://github.com/other/repo/pull/42')!

    expect(isRestatedPrLabel('other/repo#42', other)).toBe(false)
    expect(isRestatedPrLabel('#42', other)).toBe(true)
  })
})

describe('loadGithubPrPreview', () => {
  const ref = { number: 164443, owner: 'NousResearch', repo: 'hermes-agent' }
  let api: Mock

  beforeEach(() => {
    setApiRequestLocalMode(false)
    setApiRequestConnection(null)
    setApiRequestProfile(null)
    __resetGithubPrPreviewCache()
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

    const a = loadGithubPrPreview(ref)
    const b = loadGithubPrPreview({ ...ref, owner: 'nousresearch' })

    answer.resolve(PREVIEW)
    expect(await a).toEqual({ data: PREVIEW, status: 'ready' })
    expect(await b).toEqual({ data: PREVIEW, status: 'ready' })
    expect(await loadGithubPrPreview(ref)).toEqual({ data: PREVIEW, status: 'ready' })
    expect(api).toHaveBeenCalledTimes(1)
    expect(api.mock.calls[0][0].path).toBe('/api/git/github-pr?number=164443&owner=NousResearch&repo=hermes-agent')
    expect(peekGithubPrPreview(ref)).toEqual({ data: PREVIEW, status: 'ready' })
  })

  it('degrades to an error entry when the endpoint is missing or fails, and retries after the TTL', async () => {
    vi.useFakeTimers()
    api.mockRejectedValueOnce(new Error('404 Not Found'))

    expect(await loadGithubPrPreview(ref)).toEqual({ retryable: false, status: 'error' })
    expect(await loadGithubPrPreview(ref)).toEqual({ retryable: false, status: 'error' })
    expect(api).toHaveBeenCalledTimes(1)

    vi.advanceTimersByTime(2 * 60_000 + 1)
    api.mockResolvedValueOnce(PREVIEW)
    expect(await loadGithubPrPreview(ref)).toEqual({ data: PREVIEW, status: 'ready' })
  })

  it.each(['502 GitHub is unavailable', '429: GitHub rate limit reached', 'Failed to fetch', 'timed out'])(
    'marks a transient failure (%s) retryable',
    async failure => {
      api.mockRejectedValueOnce(new Error(failure))
      expect(await loadGithubPrPreview(ref)).toEqual({ retryable: true, status: 'error' })
    }
  )

  it.each(['404: pull request not found or not accessible', '403 Forbidden', '401: Unauthorized', '400 Bad Request'])(
    'marks a verdict on the PR (%s) not retryable',
    async failure => {
      api.mockRejectedValueOnce(new Error(failure))
      expect(await loadGithubPrPreview(ref)).toEqual({ retryable: false, status: 'error' })
    }
  )

  it('treats a malformed answer as unavailable', async () => {
    api.mockResolvedValueOnce({ detail: 'nope' })
    expect(await loadGithubPrPreview(ref)).toEqual({ retryable: false, status: 'error' })
  })

  it('keeps the last good data when a refresh fails', async () => {
    vi.useFakeTimers()
    api.mockResolvedValueOnce({ ...PREVIEW, state: 'open', merged: false })
    expect((await loadGithubPrPreview(ref)).status).toBe('ready')

    vi.advanceTimersByTime(5 * 60_000 + 1)
    api.mockRejectedValueOnce(new Error('offline'))
    expect(await loadGithubPrPreview(ref)).toMatchObject({ data: { state: 'open' }, status: 'ready' })
  })

  it("asks another gateway or profile anew instead of reusing the first owner's cached error", async () => {
    const withoutAccess = { connectionId: null, identity: 'local', profile: null }
    const withAccess = { connectionId: 'remote-1', identity: 'remote-1', profile: 'work' }
    api.mockRejectedValueOnce(new Error('404 Not Found')).mockResolvedValueOnce(PREVIEW)

    expect(await loadGithubPrPreview(ref, withoutAccess)).toEqual({ retryable: false, status: 'error' })
    expect(await loadGithubPrPreview(ref, withAccess)).toEqual({ data: PREVIEW, status: 'ready' })
    expect(api).toHaveBeenCalledTimes(2)
    expect(api.mock.calls[1][0]).toMatchObject({ connectionId: 'remote-1', profile: 'work' })
    expect(peekGithubPrPreview(ref, withoutAccess)).toEqual({ retryable: false, status: 'error' })
  })

  it('sends the lookup to the current connection and profile and keys it by them', async () => {
    setApiRequestConnection('remote-1')
    setApiRequestProfile('work')

    try {
      api.mockResolvedValueOnce(PREVIEW)
      expect(await loadGithubPrPreview(ref)).toEqual({ data: PREVIEW, status: 'ready' })
      expect(api.mock.calls[0][0]).toMatchObject({ connectionId: 'remote-1', passive: true, profile: 'work' })

      setApiRequestProfile('other')
      expect(peekGithubPrPreview(ref)).toEqual({ status: 'loading' })
    } finally {
      setApiRequestConnection(null)
      setApiRequestProfile(null)
    }
  })

  it('drops the last good preview when the owner now answers not found or unauthorized', async () => {
    for (const failure of ['404: pull request not found or not accessible', '403 Forbidden', '401: Unauthorized']) {
      __resetGithubPrPreviewCache()
      vi.useFakeTimers()
      api.mockResolvedValueOnce({ ...PREVIEW, state: 'open', merged: false })
      expect((await loadGithubPrPreview(ref)).status).toBe('ready')

      vi.advanceTimersByTime(5 * 60_000 + 1)
      api.mockRejectedValueOnce(new Error(failure))
      expect(await loadGithubPrPreview(ref)).toEqual({ retryable: false, status: 'error' })
      vi.useRealTimers()
    }
  })

  it('a tile owner overrides the window owner; an unscoped surface keeps the window owner', () => {
    setApiRequestConnection('local')
    setApiRequestProfile('default')

    try {
      expect(githubPrOwnerFor({ connectionId: 'remote-1', profile: 'work' })).toEqual({
        connectionId: 'remote-1',
        identity: 'remote-1',
        profile: 'work'
      })
      expect(githubPrOwnerFor({ profile: 'work' })).toEqual({
        connectionId: 'local',
        identity: 'local',
        profile: 'work'
      })
      expect(githubPrOwnerFor({})).toEqual({ connectionId: 'local', identity: 'local', profile: 'default' })
    } finally {
      setApiRequestConnection(null)
      setApiRequestProfile(null)
    }
  })

  it('a tile on another gateway without its own profile does not inherit the window profile', () => {
    setApiRequestConnection('local')
    setApiRequestProfile('work')

    try {
      // Same gateway (by pin or by identity): the window's profile still applies.
      expect(githubPrOwnerFor({ connectionId: 'local' })).toEqual({
        connectionId: 'local',
        identity: 'local',
        profile: 'work'
      })
      expect(githubPrOwnerFor({ connectionId: 'local', profile: null })).toEqual({
        connectionId: 'local',
        identity: 'local',
        profile: 'work'
      })
      // Another gateway: its default profile, never the window's `work`.
      expect(githubPrOwnerFor({ connectionId: 'remote-1' })).toEqual({
        connectionId: 'remote-1',
        identity: 'remote-1',
        profile: null
      })
      expect(githubPrOwnerFor({ connectionId: 'remote-1', profile: null })).toEqual({
        connectionId: 'remote-1',
        identity: 'remote-1',
        profile: null
      })
    } finally {
      setApiRequestConnection(null)
      setApiRequestProfile(null)
    }
  })

  it('a cross-gateway tile sends no profile with its lookup', async () => {
    setApiRequestConnection('local')
    setApiRequestProfile('work')

    try {
      api.mockResolvedValueOnce(PREVIEW)
      expect((await loadGithubPrPreview(ref, githubPrOwnerFor({ connectionId: 'remote-1' }))).status).toBe('ready')
      expect(api.mock.calls[0][0].connectionId).toBe('remote-1')
      expect(api.mock.calls[0][0]).not.toHaveProperty('profile')
    } finally {
      setApiRequestConnection(null)
      setApiRequestProfile(null)
    }
  })

  it('keeps at most four lookups in flight and drains the rest in order', async () => {
    const pending: Array<{ path: string; resolve: (value: unknown) => void; reject: (error: Error) => void }> = []
    let inFlight = 0
    let peak = 0

    api.mockImplementation(({ path }: { path: string }) => {
      inFlight += 1
      peak = Math.max(peak, inFlight)

      return new Promise((resolve, reject) => {
        pending.push({
          path,
          reject: error => {
            inFlight -= 1
            reject(error)
          },
          resolve: value => {
            inFlight -= 1
            resolve(value)
          }
        })
      })
    })

    const numbers = Array.from({ length: 10 }, (_, i) => i + 1)
    const lookups = numbers.map(number => loadGithubPrPreview({ ...ref, number }))
    const flush = () => new Promise(resolve => setTimeout(resolve, 0))

    await flush()
    expect(api).toHaveBeenCalledTimes(4)

    // A failure frees its slot just like an answer does.
    pending.shift()!.reject(new Error('502 GitHub is unavailable'))

    while (pending.length) {
      await flush()
      const next = pending.shift()!
      next.resolve({ ...PREVIEW, number: Number(/number=(\d+)/.exec(next.path)![1]) })
      expect(inFlight).toBeLessThanOrEqual(4)
    }

    const entries = await Promise.all(lookups)
    expect(peak).toBe(4)
    expect(api).toHaveBeenCalledTimes(10)
    expect(api.mock.calls.map(([request]) => Number(/number=(\d+)/.exec(request.path)![1]))).toEqual(numbers)
    expect(entries[0]).toEqual({ retryable: true, status: 'error' })
    expect(entries.slice(1).every(entry => entry.status === 'ready')).toBe(true)

    // Every slot came back: a fresh burst starts four lookups at once again.
    api.mockReset()
    api.mockResolvedValue(PREVIEW)
    await Promise.all(numbers.map(number => loadGithubPrPreview({ ...ref, number: number + 100 })))
    expect(api).toHaveBeenCalledTimes(10)
  })

  it('resetGithubPrPreviews forgets every cached preview', async () => {
    api.mockResolvedValueOnce(PREVIEW)
    expect((await loadGithubPrPreview(ref)).status).toBe('ready')
    resetGithubPrPreviews()
    expect(peekGithubPrPreview(ref)).toEqual({ status: 'loading' })
  })

  it('drops queued untagged lookups on gateway switch or cancellation so they never hit the new gateway', async () => {
    setApiRequestLocalMode(false)
    setApiRequestConnection(null)
    setApiRequestProfile('default')

    const resolvers: Array<() => void> = []
    api.mockImplementation(
      () =>
        new Promise(resolve => {
          resolvers.push(() => resolve(PREVIEW))
        })
    )

    const numbers = Array.from({ length: 8 }, (_, i) => i + 1)
    const lookups = numbers.map(number => loadGithubPrPreview({ ...ref, number }).catch(() => null))
    const flush = () => new Promise(resolve => setTimeout(resolve, 0))

    await flush()
    expect(api).toHaveBeenCalledTimes(4)

    // Switch to another gateway while #5..#8 are still queued waiting for slots.
    setApiRequestConnection('gw-new')
    setApiRequestProfile('work')
    resetGithubPrPreviews()

    // Release the 4 in-flight lookups; the 4 queued ones must drop without calling the new gateway.
    while (resolvers.length) {
      resolvers.shift()!()
      await flush()
    }

    await Promise.all(lookups)
    expect(api).toHaveBeenCalledTimes(4)

    // Slots are clean: a fresh lookup on the new gateway still runs immediately.
    api.mockReset()
    api.mockResolvedValueOnce(PREVIEW)
    expect((await loadGithubPrPreview({ ...ref, number: 99 })).status).toBe('ready')
    expect(api).toHaveBeenCalledTimes(1)
    expect(api.mock.calls[0][0]).toMatchObject({ connectionId: 'gw-new', profile: 'work' })
  })

  it('does not call anything without a bridge', async () => {
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: undefined, writable: true })
    expect(await loadGithubPrPreview(ref)).toEqual({ retryable: false, status: 'error' })
  })

  it('keys case-insensitively', () => {
    expect(githubPrKey({ number: 1, owner: 'A', repo: 'B' })).toBe(githubPrKey({ number: 1, owner: 'a', repo: 'b' }))
  })
})
