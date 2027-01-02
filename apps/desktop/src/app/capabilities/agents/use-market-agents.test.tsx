import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { PROFILE_CREATE_TIMEOUT_MS } from '@/api/profiles'
import { useFreshSessionRequest } from '@/app/contrib/wiring-effects'
import { marketSkipKey } from '@/lib/market-skip-prefs'
import { queryClient } from '@/lib/query-client'
import { $agentStarters, agentStartersKey, resetAgentStarters } from '@/store/agent-starters'
import { freshDraftScope, rotateFreshDraftKey, stashSessionDraft, takeSessionDraft } from '@/store/composer'
import * as gateway from '@/store/gateway'
import { $notifications, dismissNotification } from '@/store/notifications'
import { $activeGatewayProfile, $profiles, resolveNewChatOwnerRoute } from '@/store/profile'
import { $routeRequest } from '@/store/recovery-requests'
import { deferred } from '@/test/deferred'

import type { CapabilityScope } from '../scope-selector'

import { paper, rows } from './agent-fixtures'
import { AgentNameTaken } from './catalog'
import { useMarketAgents } from './use-market-agents'
import { useMarketAgentCount } from './use-market-receipts'

const bridge = window.hermesDesktop
const originalScope = $apiRequestScope.get()
const recipe = { id: paper.name, name: 'notes-2' }
const local = { connectionId: 'local', profile: 'work' }
const catalog = '/api/profiles/catalog'

afterEach(() => {
  cleanup()
  queryClient.clear()
  window.localStorage.clear()
  vi.restoreAllMocks()
  window.hermesDesktop = bridge
  $activeGatewayProfile.set('default')
  $apiRequestScope.set(originalScope)
  $profiles.set([])
  resetAgentStarters()
})

function mount(profile: CapabilityScope['profile'] = local) {
  let installed: (typeof recipe)[] = []
  const api = vi.fn(async ({ path, method, body }) => {
    if (path === '/api/profiles') {
      return { profiles: [{ name: 'notes' }, ...installed] }
    }
    if (path !== catalog) {
      throw new Error(path)
    }
    if (method === 'POST') {
      installed = [...installed, body]
      return { name: body.name, warnings: ['Check the provider'] }
    }
    return { installed, entries: rows }
  })
  const getAgentRoster = vi.fn(async () => ({ agents: [], sources: [] }))
  window.hermesDesktop = { api, getAgentRoster } as unknown as Window['hermesDesktop']
  $apiRequestScope.set({ connectionId: 'office', profile: 'work' })
  const { result, unmount } = renderHook(
    () => {
      useFreshSessionRequest(rotateFreshDraftKey)
      return useMarketAgents({
        profile,
        key: 'work',
        crossBackend: profile === local,
        options: [],
        value: '',
        onChange: vi.fn()
      })
    },
    {
      wrapper: ({ children }: { children: ReactNode }) => (
        <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
      )
    }
  )
  return { api, getAgentRoster, result, unmount }
}

it('pins an explicit local scope against a remote primary and distinguishes collisions from receipts', async () => {
  const { api, getAgentRoster, result } = mount()
  await waitFor(() => expect(result.current.names).toEqual(['notes']))
  expect(result.current.connectionId).toBe('local')
  expect(result.current.setupRoute).toEqual({ ...local, remote: false })
  expect(result.current.installed).toEqual([])
  await expect(result.current.add('notes', 'notes')).rejects.toThrow(/in use/)
  const creating = result.current.add(recipe.id, recipe.name)
  await expect(result.current.add(recipe.id, recipe.name)).rejects.toThrow(/in use/)
  await expect(creating).resolves.toEqual({ name: recipe.name, warnings: ['Check the provider'] })
  await waitFor(() => expect(result.current.installed).toEqual([recipe]))
  expect(result.current.names).toContain(recipe.name)
  expect(api.mock.calls.filter(([call]) => call.method === 'POST')).toEqual([
    [expect.objectContaining({ path: catalog, body: recipe, timeoutMs: PROFILE_CREATE_TIMEOUT_MS })]
  ])
  for (const [request] of api.mock.calls) {
    expect(request).toMatchObject(local)
  }
  expect(getAgentRoster).toHaveBeenCalled()
  expect($profiles.get()).toEqual([])
})

it('clears only the returned copy’s skips and setup cache before publishing a successful Add', async () => {
  const { result, api } = mount()
  await waitFor(() => expect(result.current.loading).toBe(false))
  vi.spyOn(queryClient, 'invalidateQueries').mockResolvedValue()
  const copies = [
    ['local', 'returned'],
    ['local', recipe.name],
    ['office', 'returned']
  ]
  const saved = copies.map(([machine, name]) => {
    const key = marketSkipKey(machine, name)
    const decisions = ['market-decisions', key, recipe.id]
    const setup = ['market-setup', machine, name, 'another-browser', recipe.id, '1.0']
    window.localStorage.setItem(key, '{}')
    queryClient.setQueryData(decisions, {})
    queryClient.setQueryData(setup, {})
    return () => [
      window.localStorage.getItem(key),
      queryClient.getQueryData(decisions),
      queryClient.getQueryData(setup)
    ]
  })
  const previous = saved.map(read => read())
  api.mockRejectedValueOnce(new Error('failed'))
  await expect(result.current.add(recipe.id, recipe.name)).rejects.toThrow('failed')
  expect(saved.map(read => read())).toEqual(previous)

  let published: typeof previous | undefined
  const stop = queryClient.getQueryCache().subscribe(({ query }) => {
    if (query.queryKey[0] === 'market-agents' && !published) {
      published = saved.map(read => read())
    }
  })
  api.mockResolvedValueOnce({ name: 'returned', warnings: [] })
  await result.current.add(recipe.id, recipe.name)
  stop()
  expect(published).toEqual([[null, undefined, undefined], ...previous.slice(1)])
})

it('posts and caches each named copy separately even without a directory refresh', async () => {
  const { api, result } = mount()
  await waitFor(() => expect(result.current.loading).toBe(false))
  vi.spyOn(queryClient, 'invalidateQueries').mockResolvedValue()
  const copies = [
    { ...recipe, display_name: 'Team Notes' },
    { ...recipe, name: 'notes-3', display_name: 'Personal Notes' }
  ]
  for (const copy of copies) {
    await result.current.add(copy.id, copy.name, `  ${copy.display_name}  `)
  }
  expect(api.mock.calls.filter(([call]) => call.method === 'POST').map(([call]) => call.body)).toEqual(copies)
  await waitFor(() => expect(result.current.installed).toEqual(copies))
  expect(result.current.entries).toEqual(rows)
})

it('follows an ambient registry owner and refreshes its directory after provisioning', async () => {
  const { result, api } = mount('work')
  await waitFor(() => expect(result.current.loading).toBe(false))
  expect(result.current.connectionId).toBe('office')
  await result.current.add(recipe.id, recipe.name)
  await waitFor(() => expect($profiles.get().map(p => p.name)).toContain(recipe.name))
  expect(api).toHaveBeenCalledWith(
    expect.objectContaining({ path: catalog, method: 'POST', connectionId: 'office', profile: 'work' })
  )
})

it('opens an empty new chat with the copy and leaves the outgoing draft alone', async () => {
  const open = vi.spyOn(gateway, 'openGatewayForAgent').mockResolvedValue()
  vi.spyOn(gateway, 'ensureGatewayForAgent').mockResolvedValue(true)
  const { result } = mount()
  const previous = freshDraftScope()
  stashSessionDraft(previous, 'keep editing', [])
  expect(await result.current.chat(recipe.name)).toBe(true)
  expect(open).toHaveBeenCalledWith('local', recipe.name, expect.anything())
  expect(resolveNewChatOwnerRoute()).toEqual({ connectionId: 'local', profile: recipe.name })
  expect(freshDraftScope()).not.toBe(previous)
  expect(takeSessionDraft(freshDraftScope()).text).toBe('')
  expect(takeSessionDraft(previous).text).toBe('keep editing')
})

it('does not replace a draft if the machine fails or the user leaves during the dial', async () => {
  const slow = deferred()
  const open = vi
    .spyOn(gateway, 'openGatewayForAgent')
    .mockRejectedValue(new Error('unexpected late dial'))
    .mockRejectedValueOnce(new Error('offline'))
    .mockReturnValueOnce(slow.promise)
  const { result, unmount } = mount()
  const previous = freshDraftScope()
  await expect(result.current.chat(recipe.name)).rejects.toThrow('offline')
  const pending = result.current.chat(recipe.name)
  unmount()
  await act(async () => {
    slow.resolve()
  })
  expect(await pending).toBe(false)
  // An add-and-open callback can also reach chat() after the page is gone.
  await result.current.chat(recipe.name)
  expect(open).toHaveBeenCalledTimes(2)
  expect(freshDraftScope()).toBe(previous)
})
it.each([
  [rows, 1],
  [[], 0],
  [undefined, 2]
] as const)('counts distinct installed IDs against optional backend entries (case %#)', async (entries, expected) => {
  const installed = [recipe, { ...recipe, name: 'another' }, { id: 'retired', name: 'old' }]
  queryClient.setQueryData(['market-agents', 'local', 'work'], { installed, entries })
  const { result } = renderHook(
    () =>
      useMarketAgentCount(
        { profile: local, key: 'work', crossBackend: true, options: [], value: '', onChange: vi.fn() },
        true
      ),
    {
      wrapper: ({ children }: { children: ReactNode }) => (
        <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
      )
    }
  )
  await waitFor(() => expect(result.current.value).toBe(expected))
})

it('uses Webapp’s explicit serving host for setup even when the foreground is elsewhere', async () => {
  const host = window.document.documentElement.dataset.hermesDesktopHost
  window.document.documentElement.dataset.hermesDesktopHost = 'browser'
  try {
    const { result } = mount()
    await waitFor(() => expect(result.current.loading).toBe(false))
    expect(result.current.setupRoute).toEqual({ ...local, remote: true })
  } finally {
    if (host === undefined) {
      delete window.document.documentElement.dataset.hermesDesktopHost
    } else {
      window.document.documentElement.dataset.hermesDesktopHost = host
    }
  }
})

it('does not invent the remote mode of an unresolved connection or use default for a copy', async () => {
  const open = vi.spyOn(gateway, 'openGatewayForAgent').mockResolvedValue()
  const { result, api } = mount({ connectionId: 'unknown', profile: 'work' })
  await waitFor(() => expect(result.current.loading).toBe(false))
  expect(result.current.setupRoute).toBeNull()
  await expect(result.current.chat('default')).rejects.toThrow()
  await expect(result.current.add(recipe.id, 'default')).rejects.toThrow()
  expect(open).not.toHaveBeenCalled()
  expect(api.mock.calls.some(([call]) => call.method === 'POST')).toBe(false)
})

it('says once that an installed agent was removed, until the reason changes', async () => {
  const copy = { ...recipe, display_name: 'Notes', recalled: 'Security problem', recalled_paused: true }
  const scope = {
    profile: local,
    key: 'local::work',
    value: 'work',
    crossBackend: false,
    options: [],
    onChange: vi.fn()
  }
  const api = vi.fn(async () => ({ installed: [copy], entries: rows }))
  window.hermesDesktop = { api } as unknown as Window['hermesDesktop']
  const open = () =>
    renderHook(() => useMarketAgentCount(scope, true), {
      wrapper: ({ children }: { children: ReactNode }) => (
        <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
      )
    })
  const first = open()
  await waitFor(() => expect($notifications.get()).toHaveLength(1))
  const [notice] = $notifications.get()
  expect(notice).toMatchObject({ title: 'Notes was removed from Agents Marketplace', message: 'Security problem' })
  expect(notice.meta).toBe('Its routines were paused and its shipped skills are off. Its chats and settings are kept.')
  expect(notice.action?.label).toBe('Agent settings')
  notice.action?.onClick()
  expect($routeRequest.get()?.path).toBe(`/settings?agentProfile=${recipe.name}&connection=local`)
  dismissNotification(notice.id)
  first.unmount()
  queryClient.clear()
  const second = open()
  await waitFor(() => expect(second.result.current.value).toBe(1))
  expect($notifications.get()).toHaveLength(0)
  second.unmount()
  queryClient.clear()
  copy.recalled = 'Another problem'
  open()
  await waitFor(() => expect($notifications.get()).toHaveLength(1))
  $notifications.set([])
})

it('caches the recipe’s starters optimistically on add before any refetch', async () => {
  const { result } = mount()
  await waitFor(() => expect(result.current.loading).toBe(false))
  vi.spyOn(queryClient, 'invalidateQueries').mockResolvedValue()
  await result.current.add(recipe.id, recipe.name, 'Morning Paper')
  expect($agentStarters.get()[agentStartersKey('local', recipe.name)]).toEqual(paper.starters)
  expect($agentStarters.get()[agentStartersKey('office', recipe.name)]).toBeUndefined()
})

it.each([
  ['a name another client took', '409: {"detail":"A profile with that name already exists."}', true],
  ['a changed release', '409: {"detail":"Agent setup or release changed. Review this agent again."}', false]
])('tells %s apart when the machine refuses an Add', async (_what, message, taken) => {
  const { api, result } = mount()
  await waitFor(() => expect(result.current.loading).toBe(false))
  api.mockRejectedValueOnce(new Error(message))
  const error = await result.current.add(recipe.id, recipe.name).catch((reason: unknown) => reason)
  expect(error instanceof AgentNameTaken).toBe(taken)
  expect((error as Error).message).toBe(taken ? 'That name is in use. Choose another.' : message)
})
