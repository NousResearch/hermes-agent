// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { StarmapGraph } from '@/types/hermes'

import { AboutYouPage } from './about-you'
import { agentPageHref, agentSettingsPage } from './agent-page-route'

const api = vi.hoisted(() => ({
  editLearningNode: vi.fn(async (..._args: unknown[]) => ({ message: 'ok', ok: true })),
  getLearningNode: vi.fn(async (..._args: unknown[]) => ({ content: '', kind: 'memory', label: '', ok: true })),
  getMemoryStatus: vi.fn(async (..._args: unknown[]) => ({ active: '', builtin_files: { memory: 0, user: 0 }, providers: [] })),
  getStarmapGraph: vi.fn((..._args: unknown[]): Promise<StarmapGraph> => new Promise(() => undefined))
}))

vi.mock('@/hermes', async importOriginal => ({ ...(await importOriginal<Record<string, unknown>>()), ...api }))
vi.mock('../hooks/use-config-record', () => ({ useHermesConfigRecord: () => ({ data: {} }) }))
vi.mock('@/components/chat/code-editor', () => ({
  CodeEditor: ({ initialValue, onChange }: { initialValue: string; onChange: (text: string) => void }) => (
    <textarea aria-label="fact editor" defaultValue={initialValue} onChange={e => onChange(e.target.value)} />
  )
}))

/** A graph whose one MEMORY.md card sits before the USER.md card, as the backend orders them. */
function graph(fact: string): StarmapGraph {
  return {
    clusters: [],
    edges: [],
    memory: [
      { body: 'Project uses pnpm', fingerprint: 'aaa', source: 'memory', title: 'Project uses pnpm' },
      { body: fact, fingerprint: 'bbb', source: 'profile', title: fact }
    ],
    nodes: [
      { id: 'memory:memory:0:aaa', kind: 'memory', label: 'Project uses pnpm' },
      { id: 'memory:profile:1:bbb', kind: 'memory', label: fact }
    ] as StarmapGraph['nodes'],
    stats: {}
  }
}

const alpha = { connectionId: 'local', profile: 'alpha' }
const beta = { connectionId: 'local', profile: 'beta' }

function page(owner: typeof alpha, client: QueryClient) {
  // The agent route remounts per owner (entry.tsx keys it by connection + profile); so does this.
  return (
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <AboutYouPage key={owner.profile} owner={owner} />
      </MemoryRouter>
    </QueryClientProvider>
  )
}

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

describe('What I know about you', () => {
  it('is reachable by its own link and lists only the facts saved about the user', async () => {
    expect(agentSettingsPage(new URL(`app:${agentPageHref(beta, { kind: 'about-you' })}`).searchParams)).toEqual({
      kind: 'about-you'
    })

    api.getStarmapGraph.mockResolvedValueOnce(graph('Prefers metric units'))
    render(page(beta, new QueryClient()))

    expect(await screen.findByText('Prefers metric units')).toBeTruthy()
    expect(screen.queryByText('Project uses pnpm')).toBeNull()
    expect(api.getStarmapGraph).toHaveBeenCalledWith(beta)
  })

  it('never shows the previous agent’s facts after a switch mid-load, and edits the shown agent’s', async () => {
    let answerAlpha: (value: StarmapGraph) => void = () => undefined
    api.getStarmapGraph.mockImplementationOnce(() => new Promise(resolve => (answerAlpha = resolve)))
    api.getStarmapGraph.mockResolvedValueOnce(graph('Beta: lives in Lisbon'))
    api.getLearningNode.mockResolvedValueOnce({ content: 'Beta: lives in Lisbon', kind: 'memory', label: '', ok: true })

    const client = new QueryClient()
    const view = render(page(alpha, client))
    view.rerender(page(beta, client))

    expect(await screen.findByText('Beta: lives in Lisbon')).toBeTruthy()
    await act(async () => answerAlpha(graph('Alpha: lives in Oslo')))
    expect(screen.queryByText('Alpha: lives in Oslo')).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: 'Edit' }))
    fireEvent.change(await screen.findByLabelText('fact editor'), { target: { value: 'Beta: lives in Porto' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))

    await waitFor(() =>
      expect(api.editLearningNode).toHaveBeenCalledWith('memory:profile:1:bbb', 'Beta: lives in Porto', beta)
    )
    expect(api.getLearningNode).toHaveBeenCalledWith('memory:profile:1:bbb', beta)
  })

  it('names an external memory provider’s notes apart from the saved list', async () => {
    api.getStarmapGraph.mockResolvedValueOnce(graph('Prefers metric units'))
    api.getMemoryStatus.mockResolvedValueOnce({ active: 'honcho', builtin_files: { memory: 1, user: 1 }, providers: [] })
    render(page(beta, new QueryClient()))

    expect(await screen.findByText('Notes kept by honcho')).toBeTruthy()
    expect(screen.getByText(/keeps its own notes about you outside this list/)).toBeTruthy()
  })
})
