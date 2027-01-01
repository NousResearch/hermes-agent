// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

vi.mock('@hermes/plugin-sdk', async () => {
  const { atom } = await import('nanostores')
  const { QueryClient } = await import('@tanstack/react-query')
  const connectionId = atom<string | null>(null)

  return {
    atom,
    queryClient: new QueryClient({ defaultOptions: { queries: { retry: false } } }),
    host: {
      notify: vi.fn(),
      navigate: vi.fn(),
      state: { connectionId, focusedSessionOwner: atom(null) },
      activeConnectionId: () => connectionId.get()
    },
    useValue: vi.fn(),
    usePluginI18n: vi.fn(),
    captureGatewayFileDownload: vi.fn()
  }
})

const { bindApi, fetchAgentProjects, projectFields } = await import('./api')
let dispose: (() => void) | undefined

afterEach(() => {
  dispose?.()
  dispose = undefined
})

const bindProjects = (projects: unknown[]) => {
  dispose = bindApi(
    (async (path: string) => (path.startsWith('/projects') ? { projects } : { current: 'default' })) as never,
    { get: (_key, fallback) => fallback, set: vi.fn(), remove: vi.fn() },
    () => vi.fn()
  )
}

describe('agent project picker data', () => {
  it("keeps an older gateway's untagged list as the requesting agent's projects", async () => {
    // A gateway from before owners were recorded ignores `all_agents` and sends no `profile`.
    bindProjects([{ id: 'p_old', name: 'Website', slug: 'website' }])

    const { projects } = await fetchAgentProjects()

    expect(projects).toEqual([{ id: 'p_old', name: 'Website', profile: '', slug: 'website' }])
    // Board writes then record no owner, exactly what that gateway understands.
    expect(projectFields(projects[0])).toEqual({ project_id: 'p_old' })
    expect(projectFields({ id: 'p_new', profile: 'research' })).toEqual({
      project_id: 'p_new',
      project_profile: 'research'
    })
  })
})
