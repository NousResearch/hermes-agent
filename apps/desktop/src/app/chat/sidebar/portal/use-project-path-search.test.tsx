// @vitest-environment jsdom
import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as ApiClient from '@/api/client'
import { notifyProjectsChanged } from '@/store/live-sync'
import { $profiles } from '@/store/profile'
import type { ProfileInfo } from '@/types/hermes'

const rig = vi.hoisted(() => ({
  calls: [] as {
    connectionId?: string
    profile?: string
    q: string
    settle: (answer: unknown, fail?: Error) => void
  }[],
  owner: 'conn-a' as null | string
}))

vi.mock('../use-simplified-agents', () => ({ useSimplifiedOwner: () => rig.owner }))

vi.mock('@/api/client', async importOriginal => ({
  ...(await importOriginal<typeof ApiClient>()),
  capabilityScoped: (scope: { connectionId?: string; profile?: string }) => scope,
  hermesApi: (request: { connectionId?: string; path: string; profile?: string }) =>
    new Promise((resolve, reject) => {
      const q = new URL(request.path, 'http://x').searchParams.get('q') ?? ''
      rig.calls.push({
        connectionId: request.connectionId,
        profile: request.profile,
        q,
        settle: (answer, fail) => (fail ? reject(fail) : resolve(answer))
      })
    })
}))

import { useProjectPathSearch } from './use-project-path-search'

let latest: ReturnType<typeof useProjectPathSearch>

function Probe({ query }: { query: string }) {
  latest = useProjectPathSearch(query)

  return null
}

const file = (display: string, path: string) => ({
  display,
  kind: 'file',
  path,
  project_id: 'p',
  project_name: 'Project A'
})

async function flush() {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(250)
  })
}

async function answerLast(results: unknown[], fail?: Error) {
  await act(async () => {
    rig.calls.at(-1)!.settle({ results }, fail)
    await Promise.resolve()
  })
}

beforeEach(() => {
  vi.useFakeTimers()
  rig.calls.length = 0
  rig.owner = 'conn-a'
  $profiles.set([{ name: 'default' } as ProfileInfo])
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
})

describe('project path answers belong to the scope that asked', () => {
  it('drops machine A rows the moment the window switches to B, while B is still answering', async () => {
    const view = render(<Probe query="Project A/Notes" />)
    await flush()
    await answerLast([file('Project A/Notes.md', '/a/Notes.md')])
    expect(latest.hits.map(hit => [hit.display, hit.connectionId])).toEqual([['Project A/Notes.md', 'conn-a']])

    rig.owner = 'conn-b'
    view.rerender(<Probe query="Project A/Notes" />)
    expect(latest.hits).toEqual([])
    expect(latest.pending).toBe(true)

    await flush()
    expect(rig.calls.at(-1)?.connectionId).toBe('conn-b')
    await answerLast([])
    expect(latest).toMatchObject({ failed: false, hits: [], pending: false })

    // Clearing and retyping the same text never revives A's answer.
    view.rerender(<Probe query="" />)
    view.rerender(<Probe query="Project A/Notes" />)
    expect(latest.hits).toEqual([])
  })

  it('drops a removed folder answer on the project change notice, with the text unchanged', async () => {
    render(<Probe query="Project A/Notes" />)
    await flush()
    await answerLast([file('Project A/Notes.md', '/a/Notes.md')])
    expect(latest.hits).toHaveLength(1)

    act(() => notifyProjectsChanged({ profiles: ['default'] }, { connectionId: 'conn-a' }))
    expect(latest.hits).toEqual([])
    await flush()
    await answerLast([])
    expect(latest).toMatchObject({ hits: [], pending: false })

    // A failed read says so; an older backend without the endpoint just has no answers.
    act(() => notifyProjectsChanged({ profiles: ['default'] }, { connectionId: 'conn-a' }))
    await flush()
    await answerLast([], new Error('500 Internal Server Error'))
    expect(latest).toMatchObject({ failed: true, pending: false })
    act(() => notifyProjectsChanged({ profiles: ['default'] }, { connectionId: 'conn-a' }))
    await flush()
    await answerLast([], new Error('404 Not Found'))
    expect(latest).toMatchObject({ failed: false, hits: [], pending: false })
  })

  it('drops the removed folder even when another machine announces a change right after', async () => {
    render(<Probe query="Project A/Notes" />)
    await flush()
    await answerLast([file('Project A/Notes.md', '/a/Notes.md')])
    const asked = rig.calls.length

    // Both notices land before React renders: only the second is the latest one.
    act(() => {
      notifyProjectsChanged({ profiles: ['default'] }, { connectionId: 'conn-a' })
      notifyProjectsChanged({ profiles: ['default'] }, { connectionId: 'conn-b' })
    })
    expect(latest.hits).toEqual([])
    await flush()
    expect(rig.calls).toHaveLength(asked + 1)
    expect(rig.calls.at(-1)?.connectionId).toBe('conn-a')
    await answerLast([])
    await flush()
    expect(latest).toMatchObject({ failed: false, hits: [], pending: false })
  })
})
