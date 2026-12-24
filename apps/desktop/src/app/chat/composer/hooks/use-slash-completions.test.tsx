import type { Unstable_TriggerItem } from '@assistant-ui/core'
import { act, cleanup, render } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { HermesGateway } from '@/hermes'
import { queryClient } from '@/lib/query-client'
import { invalidateSlashCompletions } from '@/lib/slash-completion-cache'

import { isSkillItem } from '../composer-utils'

import { useSlashCompletions } from './use-slash-completions'

const CATALOG = {
  categories: [{ name: 'Session', pairs: [['/new', 'Start a new session']] }],
  pairs: [
    ['/new', 'Start a new session'],
    ['/work', 'Kick off a task in a fresh worktree']
  ]
}

// A catalog shaped like a real install: a couple of skills the user lives in,
// a bundled one they have never opened, and one of their own they haven't
// either.
const RANKED_CATALOG = {
  categories: [{ name: 'Session', pairs: [['/new', 'Start a new session']] }],
  pairs: [
    ['/new', 'Start a new session'],
    ['/docx', 'Edit Word documents'],
    ['/research', 'Look it up before answering'],
    ['/research-paper-writing', 'Write an academic paper'],
    ['/work', 'Kick off a task in a fresh worktree']
  ],
  skills: {
    '/docx': { usage: 0, origin: 'local' },
    '/research': { usage: 60, origin: 'local' },
    '/research-paper-writing': { usage: 0, origin: 'bundled' },
    '/work': { usage: 172, origin: 'local' }
  }
}

const commandsOf = (items: readonly Unstable_TriggerItem[]) =>
  items.map(item => (item.metadata as { command?: string })?.command)

function harness(gateway: HermesGateway, options: { profile?: string } = {}) {
  const api: { search?: (query: string) => readonly Unstable_TriggerItem[] } = {}

  function Probe() {
    const { adapter } = useSlashCompletions({ gateway, ...options })
    api.search = adapter?.search

    return null
  }

  render(<Probe />)

  return api as { search: (query: string) => readonly Unstable_TriggerItem[] }
}

/** Drive the adapter until its async fetch has settled into `search`'s result. */
async function completions(api: { search: (query: string) => readonly Unstable_TriggerItem[] }, query: string) {
  await act(async () => {
    api.search(query)
    await Promise.resolve()
  })

  // The debounce is skipped only for cached queries; give the timer a beat.
  await act(async () => {
    await new Promise(resolve => setTimeout(resolve, 120))
  })

  return api.search(query)
}

afterEach(() => {
  cleanup()
  queryClient.clear()
})

describe('useSlashCompletions', () => {
  it('serves the bare-slash catalog from cache instead of re-requesting it', async () => {
    const request = vi.fn().mockResolvedValue(CATALOG)
    const api = harness({ request } as unknown as HermesGateway)

    await completions(api, '')
    expect(request).toHaveBeenCalledTimes(1)

    // Reopening `/` must not hit the gateway again.
    queryClient.setQueryData(['unrelated'], 1)
    await completions(api, '')
    expect(request).toHaveBeenCalledTimes(1)

    // …until something that changes the command set invalidates it.
    await act(async () => invalidateSlashCompletions())
    await completions(api, '')
    expect(request).toHaveBeenCalledTimes(2)
  })

  // A draft has no session yet, so the backend would otherwise scan the LAUNCH
  // profile's skills; the tile's rail-selected profile must ride along (#124651).
  it('scopes a sessionless catalog and typed lookup to the routed profile', async () => {
    const request = vi.fn().mockResolvedValue({ ...CATALOG, items: [] })
    const api = harness({ request } as unknown as HermesGateway, { profile: 's6probe-b' })

    await completions(api, '')
    await completions(api, 'b-only')

    expect(request).toHaveBeenCalledWith('commands.catalog', { profile: 's6probe-b' })
    expect(request).toHaveBeenCalledWith('complete.slash', { text: '/b-only', profile: 's6probe-b' })
  })

  // A `/` typed mid-message is a reference dropped into prose, so the trigger
  // filters the list to skills (use-composer-trigger). A bare mid-message `/`
  // resolves to the same empty query as an opening `/`, so that filter runs
  // over the catalog — which listed no skill-group rows at all, leaving the
  // inline popover empty. Asserted through isSkillItem, the real predicate.
  it('leaves only skills for a mid-message slash', async () => {
    const request = vi.fn().mockResolvedValue(CATALOG)
    const api = harness({ request } as unknown as HermesGateway)

    const inline = (await completions(api, '')).filter(isSkillItem)

    expect(inline.map(item => (item.metadata as { command?: string })?.command)).toEqual(['/work'])
  })

  // An alphabetical `/` menu buries the skills someone runs daily under the
  // ones that shipped with Hermes and were never opened.
  it('orders skills by use and hides never-used built-ins on a bare slash', async () => {
    const request = vi.fn().mockResolvedValue(RANKED_CATALOG)
    const api = harness({ request } as unknown as HermesGateway)

    const skills = commandsOf((await completions(api, '')).filter(isSkillItem))

    expect(skills).toEqual(['/work', '/research', '/docx'])
  })

  // Typing is a search, and a search that hides a match is broken. Order
  // stays the backend's (fuzzy score, then usage) — a second client usage
  // sort is what buried `/review` under skills.
  it('keeps backend order on a typed query and does not hide matches', async () => {
    const request = vi.fn().mockImplementation((method: string) =>
      Promise.resolve(
        method === 'commands.catalog'
          ? RANKED_CATALOG
          : {
              items: [
                {
                  text: '/research-paper-writing',
                  display: '/research-paper-writing',
                  kind: 'skill',
                  meta: 'Write a paper'
                },
                { text: '/research', display: '/research', kind: 'skill', meta: 'Look it up' }
              ]
            }
      )
    )

    const api = harness({ request } as unknown as HermesGateway)

    expect(commandsOf(await completions(api, 'research'))).toEqual(['/research-paper-writing', '/research'])
  })

  it('keeps a registry command in Commands even when the desktop table has no row', async () => {
    const request = vi.fn().mockImplementation((method: string) =>
      Promise.resolve(
        method === 'commands.catalog'
          ? CATALOG
          : {
              items: [
                { text: '/refine', display: '/refine', kind: 'command', meta: 'Review this conversation' },
                { text: '/docx', display: '/docx', kind: 'skill', meta: 'Edit Word documents' },
                { text: '/compress', display: '/compress', kind: 'command', meta: 'Compress context' }
              ]
            }
      )
    )

    const api = harness({ request } as unknown as HermesGateway)
    const items = await completions(api, 're')

    const groupOf = (command: string) =>
      (items.find(item => (item.metadata as { command?: string })?.command === command)?.metadata as { group?: string })
        ?.group

    expect(commandsOf(items)).toEqual(['/refine', '/compress', '/docx'])
    expect(groupOf('/refine')).toBe('Commands')
    expect(groupOf('/compress')).toBe('Commands')
    expect(groupOf('/docx')).toBe('Skills')
  })

  it('isolates commands.catalog per session when a warm chat moves folders or another chat fails in flight', async () => {
    const { setSessions } = await import('@/store/session')
    const { $sessionStates } = await import('@/store/session-states')
    const movedCatalog = { categories: [], pairs: [['/moved-skill', 'Moved skill']] }
    const repoACatalog = { categories: [], pairs: [['/repo-a-skill', 'Repo A skill']] }

    // Warm chat A still carries /repo/a in $sessionStates while its sidebar row already moved to /repo/b.
    $sessionStates.set({
      's-a': { cwd: '/repo/a' } as never,
      's-b': { cwd: '/repo/a' } as never,
      's-fail': { cwd: '/repo/c' } as never,
      's-ok': { cwd: '/repo/c' } as never
    })
    setSessions([
      { id: 's-a', cwd: '/repo/b' } as never,
      { id: 's-b', cwd: '/repo/a' } as never
    ])

    let rejectFail!: (error: Error) => void
    const request = vi.fn((_method: string, params: { session_id?: string }) => {
      if (params.session_id === 's-a') {
        return Promise.resolve(movedCatalog)
      }
      if (params.session_id === 's-b') {
        return Promise.resolve(repoACatalog)
      }
      if (params.session_id === 's-fail') {
        return new Promise((_resolve, reject) => {
          rejectFail = reject
        })
      }

      return Promise.resolve(repoACatalog)
    })
    const gateway = { request } as unknown as HermesGateway

    try {
      const mount = (sessionId: string) => {
        const api: { search?: (q: string) => readonly Unstable_TriggerItem[] } = {}
        function Probe() {
          api.search = useSlashCompletions({ gateway, sessionId }).adapter?.search

          return null
        }
        render(<Probe />)

        return api as { search: (q: string) => readonly Unstable_TriggerItem[] }
      }

      const apiA = mount('s-a')
      expect(commandsOf(await completions(apiA, ''))).toContain('/moved-skill')

      // Chat B in /repo/a must fetch its own catalog instead of reading A's moved catalog.
      const apiB = mount('s-b')
      expect(commandsOf(await completions(apiB, ''))).toContain('/repo-a-skill')
      expect(request.mock.calls.filter(([, p]) => p.session_id === 's-b').length).toBeGreaterThanOrEqual(1)

      // Chat s-ok in /repo/c must not inherit an in-flight rejection from s-fail.
      mount('s-fail')
      await act(async () => {
        await Promise.resolve()
      })
      const apiOk = mount('s-ok')
      rejectFail(new Error('session closed'))
      expect(commandsOf(await completions(apiOk, ''))).toContain('/repo-a-skill')
    } finally {
      $sessionStates.set({})
      setSessions([])
    }
  })
})
