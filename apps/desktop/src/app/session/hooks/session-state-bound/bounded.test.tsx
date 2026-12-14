import { act, cleanup, render } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import { rehydrateLiveSessionStatuses } from '@/app/contrib/hooks/use-background-sync'
import { useSessionStateCache } from '@/app/session/hooks/use-session-state-cache'
import {
  $backgroundRunningSessionIds,
  $backgroundStatusBySession,
  reconcileBackgroundProcesses,
  refreshBackgroundProcesses
} from '@/store/composer-status'
import { $gateway } from '@/store/gateway'
import { $activeSessionId } from '@/store/session'
import { $sessionStates } from '@/store/session-states'
import { $subagentsBySession, upsertSubagent } from '@/store/subagents'

// #169813: $sessionStates must stay bounded by the warm transcript LRU plus
// runtimes that still own live work, and live work must keep its chat binding.

type Cache = ReturnType<typeof useSessionStateCache>

function mount() {
  let cache: Cache | null = null

  function Harness() {
    cache = useSessionStateCache({
      activeSessionId: null,
      busyRef: { current: false },
      selectedStoredSessionId: null,
      setAwaitingResponse: () => {},
      setBusy: () => {},
      setMessages: () => {}
    })

    return null
  }

  render(<Harness />)

  const add = (runtimeId: string, storedId: string) =>
    act(() => {
      cache!.updateSessionState(
        runtimeId,
        state => ({ ...state, messages: [{ id: 'm', parts: [{ text: 'done', type: 'text' }], role: 'assistant' }] }),
        storedId
      )
    })

  let fill = 0
  const pressure = (count = 25) => {
    for (let i = 0; i < count; i += 1) {
      fill += 1
      add(`fill-${fill}`, `fill-stored-${fill}`)
    }
  }

  return { add, pressure }
}

const entries = (prefix: string) => Object.keys($sessionStates.get()).filter(id => id.startsWith(prefix))

afterEach(() => {
  cleanup()
  $activeSessionId.set(null)
  $sessionStates.set({})
  $backgroundStatusBySession.set({})
  $subagentsBySession.set({})
  $gateway.set(null as never)
})

it('stays bounded across waves of running work, settlement and idle active_list polls', () => {
  const { add, pressure } = mount()
  const sizes: number[] = []

  for (let wave = 0; wave < 3; wave += 1) {
    const ids = Array.from({ length: 32 }, (_, i) => `child-${wave}-${i}`)

    for (const id of ids) {
      add(id, `stored-${id}`)
      upsertSubagent(id, { goal: 'goal', status: 'running', subagent_id: 'sub' })
    }

    pressure()
    // Evicted from the LRU while running: the binding survives.
    expect(ids.every(id => $sessionStates.get()[id]?.storedSessionId === `stored-${id}`)).toBe(true)

    for (const id of ids) {
      upsertSubagent(id, { goal: 'goal', status: 'completed', subagent_id: 'sub' })
    }

    // The poll lists every unfinalized session as idle, then forgets them.
    rehydrateLiveSessionStatuses({
      sessions: ids.map(id => ({ id, session_key: `stored-${id}`, status: 'idle' as const }))
    })
    rehydrateLiveSessionStatuses({ sessions: [] })
    pressure()
    sizes.push(entries('child').length)
  }

  expect(sizes).toEqual([0, 0, 0])
  expect(Object.keys($sessionStates.get()).length).toBeLessThanOrEqual(24)
})

it('keeps a chat with a running background process bound while 40 other chats cycle through', () => {
  const { add, pressure } = mount()

  add('runner', 'runner-stored')
  reconcileBackgroundProcesses('runner', [{ session_id: 'proc', status: 'running' }] as never)
  pressure(40)

  expect($sessionStates.get().runner?.storedSessionId).toBe('runner-stored')
  expect($backgroundRunningSessionIds.get()).toContain('runner-stored')
  expect(Object.keys($sessionStates.get()).length).toBeLessThanOrEqual(25)

  // Once the process exits, the next ordinary eviction lets it go.
  reconcileBackgroundProcesses('runner', [{ exit_code: 0, session_id: 'proc', status: 'exited' }] as never)
  pressure(1)
  expect($sessionStates.get().runner).toBeUndefined()
})

it('keeps the binding while a child hands off processes through an in-flight process.list read', async () => {
  const { add, pressure } = mount()
  let resolve: (value: unknown) => void = () => {}
  $gateway.set({ request: () => new Promise(done => (resolve = done)) } as never)

  add('parent', 'parent-stored')
  upsertSubagent('parent', { goal: 'goal', status: 'running', subagent_id: 'sub' })
  pressure()
  upsertSubagent('parent', { goal: 'goal', status: 'completed', subagent_id: 'sub' })
  const read = refreshBackgroundProcesses('parent')
  // An unrelated chat pushes another eviction while the read is out.
  pressure()
  expect($sessionStates.get().parent?.storedSessionId).toBe('parent-stored')

  resolve({ processes: [{ session_id: 'proc', status: 'running' }] })
  await read
  expect($backgroundRunningSessionIds.get()).toContain('parent-stored')
})
