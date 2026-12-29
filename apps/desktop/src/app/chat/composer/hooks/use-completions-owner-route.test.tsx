import type { Unstable_TriggerItem } from '@assistant-ui/core'
import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesGateway } from '@/hermes'
import { queryClient } from '@/lib/query-client'
import type * as GatewayStore from '@/store/gateway'
import { $newChatRoute } from '@/store/profile'
import {
  $currentCwd,
  $currentCwdExplicit,
  _resetSessionOwnerHintsForTests,
  setSessionOwnerHint
} from '@/store/session'

import { useAtCompletions } from './use-at-completions'
import { useSlashCompletions } from './use-slash-completions'

const routed = vi.hoisted(() => ({
  requestGatewayForAgent: vi.fn()
}))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<typeof GatewayStore>()),
  requestGatewayForAgent: routed.requestGatewayForAgent
}))

const SESSION = 'sess-research-1'
const OWNER = { connectionId: 'local', profile: 'research' }

const CATALOG = {
  categories: [{ name: 'Session', pairs: [['/new', 'Start a new session']] }],
  pairs: [['/new', 'Start a new session']]
}

// The ambient (launch-profile) socket of a multiplexed local gateway: its
// authority refuses another profile's session_id, exactly like
// gateway/session_discovery.py and gateway/session_complete_path.py do.
function ambientGateway() {
  return {
    request: vi.fn(async () => {
      throw new Error('not_found')
    })
  } as unknown as HermesGateway & { request: ReturnType<typeof vi.fn> }
}

function ownerAnswers(method: string, params: Record<string, unknown>) {
  if (method === 'commands.catalog') {
    return CATALOG
  }

  if (method === 'complete.slash') {
    return { items: [{ text: '/research-only', display: '/research-only' }], replace_from: 1 }
  }

  return { items: [{ text: `@file:${String(params.word).slice(1)}notes.md`, display: 'notes.md' }] }
}

type Search = (query: string) => readonly Unstable_TriggerItem[]

/** Read through `api` each time: the adapter re-renders with its results. */
async function settle(api: { search?: Search }, query: string) {
  await act(async () => {
    api.search!(query)
    await Promise.resolve()
  })
  await act(async () => {
    await new Promise(resolve => setTimeout(resolve, 150))
  })

  return api.search!(query)
}

beforeEach(() => {
  routed.requestGatewayForAgent.mockImplementation(
    async (_connectionId: string, _profile: string, method: string, params: Record<string, unknown>) =>
      ownerAnswers(method, params)
  )
  setSessionOwnerHint(SESSION, OWNER)
})

afterEach(() => {
  cleanup()
  queryClient.clear()
  _resetSessionOwnerHintsForTests()
  $newChatRoute.set(null)
  $currentCwd.set('')
  $currentCwdExplicit.set(false)
  routed.requestGatewayForAgent.mockReset()
})

// #141583: a non-primary-profile window's composer sent completion RPCs on the
// window's ambient socket, whose authority is the launch profile's — every `/`
// and `@` lookup for another profile's session came back not_found and the
// palette said "No matches". Completions must go to the session's owner.
describe('composer completions route to the session owner', () => {
  it('serves / catalog and typed lookups from the owning profile, not the ambient socket', async () => {
    const gateway = ambientGateway()
    const api: { search?: Search } = {}

    function Probe() {
      api.search = useSlashCompletions({ gateway, sessionId: SESSION }).adapter?.search

      return null
    }

    render(<Probe />)

    const bare = await settle(api, '')
    const typed = await settle(api, 'res')

    expect(bare.map(item => (item.metadata as { command?: string }).command)).toContain('/new')
    expect(typed.map(item => (item.metadata as { command?: string }).command)).toContain('/research-only')
    expect(gateway.request).not.toHaveBeenCalled()
    expect(routed.requestGatewayForAgent).toHaveBeenCalledWith('local', 'research', 'commands.catalog', {
      session_id: SESSION
    })
    expect(routed.requestGatewayForAgent).toHaveBeenCalledWith('local', 'research', 'complete.slash', {
      session_id: SESSION,
      text: '/res'
    })
  })

  it('asks for an unsent chat’s files with the agent, machine and folder its Send creates with', async () => {
    const gateway = ambientGateway()
    const api: { search?: Search } = {}
    $newChatRoute.set({ connectionId: 'studio', profile: 'research', targetProfile: 'writer' })
    $currentCwd.set('/default-project')
    $currentCwdExplicit.set(false)

    function Probe() {
      api.search = useAtCompletions({ cwd: '/chip', gateway, sessionId: null }).adapter?.search

      return null
    }

    render(<Probe />)

    const asked = async () => {
      await settle(api, 'no')

      return routed.requestGatewayForAgent.mock.lastCall!
    }

    const inherited = await asked()
    act(() => $currentCwdExplicit.set(true))
    const picked = await asked()

    for (const [call, explicit] of [
      [inherited, false],
      [picked, true]
    ] as const) {
      expect(call).toEqual([
        'studio',
        'research',
        'complete.path',
        { cwd: '/default-project', cwd_explicit: explicit, draft: true, profile: 'writer', word: '@no' }
      ])
    }

    // A backend predating the fields cannot be told the folder was picked, so it is not asked again
    // for a named agent: it could list the agent's own folder instead.
    routed.requestGatewayForAgent.mockClear()
    routed.requestGatewayForAgent.mockRejectedValue(new Error('invalid_params'))
    await settle(api, 'other')
    expect(routed.requestGatewayForAgent).toHaveBeenCalledTimes(1)
    expect(gateway.request).not.toHaveBeenCalled()

    // An inherited folder means the same thing there, so that backend still answers.
    act(() => $currentCwdExplicit.set(false))
    await settle(api, 'third')
    expect(routed.requestGatewayForAgent.mock.lastCall![3]).toEqual({
      cwd: '/default-project',
      profile: 'writer',
      word: '@third'
    })
  })

  it('does not replay an ambient answer once the session owner resolves', async () => {
    // Before the owner hint lands the lookup rides the ambient socket (completions
    // are advisory). That answer is the launch profile's catalog; it must not be
    // served from cache for the same session once its real owner is known.
    _resetSessionOwnerHintsForTests()

    const gateway = {
      request: vi.fn(async () => ({
        categories: [{ name: 'Session', pairs: [['/launch-only', 'Launch profile command']] }],
        pairs: [['/launch-only', 'Launch profile command']]
      }))
    } as unknown as HermesGateway & { request: ReturnType<typeof vi.fn> }

    const api: { search?: Search } = {}

    function Probe() {
      api.search = useSlashCompletions({ gateway, sessionId: SESSION }).adapter?.search

      return null
    }

    const view = render(<Probe />)

    const commands = (items: readonly Unstable_TriggerItem[]) =>
      items.map(item => (item.metadata as { command?: string }).command)

    expect(commands(await settle(api, ''))).toContain('/launch-only')

    setSessionOwnerHint(SESSION, OWNER)
    // A fresh composer (next popover open, a pane remount) asks the shared
    // completion cache again; only the owner-scoped key keeps it honest.
    view.unmount()
    render(<Probe />)

    const owned = commands(await settle(api, ''))

    expect(owned).toContain('/new')
    expect(owned).not.toContain('/launch-only')
    expect(routed.requestGatewayForAgent).toHaveBeenCalledWith('local', 'research', 'commands.catalog', {
      session_id: SESSION
    })
  })

  it('serves @ path completions from the owning profile, not the ambient socket', async () => {
    const gateway = ambientGateway()
    const api: { search?: Search } = {}

    function Probe() {
      api.search = useAtCompletions({ cwd: '/repo', gateway, sessionId: SESSION }).adapter?.search

      return null
    }

    render(<Probe />)

    const items = await settle(api, 'no')

    expect(items.map(item => (item.metadata as { rawText?: string }).rawText)).toContain('@file:nonotes.md')
    expect(gateway.request).not.toHaveBeenCalled()
    expect(routed.requestGatewayForAgent).toHaveBeenCalledWith('local', 'research', 'complete.path', {
      cwd: '/repo',
      session_id: SESSION,
      word: '@no'
    })
  })
})
