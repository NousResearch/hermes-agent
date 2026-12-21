// @vitest-environment jsdom
import { act, renderHook } from '@testing-library/react'
import { expect, it, vi } from 'vitest'

import type { GatewayRequester } from '@/app/contrib/types'
import type * as SessionRequestRouter from '@/store/session-request-router'
import type { SessionOwnerRoute } from '@/store/session-request-router'
import type * as SessionStates from '@/store/session-states'

import { useLiveVoiceAdmissions } from './live-voice-admissions'

const owner = vi.hoisted(() => ({ route: null as null | SessionOwnerRoute }))
const routed = vi.hoisted(() => [] as { method: string; owner: unknown; params: unknown }[])
// What the next routed requests answer (a receipt's status, or a failure); `{ status: 'queued' }` after.
const replies = vi.hoisted(() => [] as (Error | { status: string })[])
const observers = vi.hoisted(() => new Set<(admission: string, status: string, submission?: string) => void>())

vi.mock('@/store/session-states', async importOriginal => ({
  ...(await importOriginal<typeof SessionStates>()),
  knownOwnerForSession: () => owner.route
}))

vi.mock('@/store/session-request-router', async importOriginal => ({
  ...(await importOriginal<typeof SessionRequestRouter>()),
  requestForSessionProfile: vi.fn(async (route: unknown, _ambient: unknown, method: string, params: unknown) => {
    routed.push({ method, owner: route, params })
    const reply = replies.shift() ?? { status: 'queued' }

    if (reply instanceof Error) {
      throw reply
    }

    return reply
  })
}))

vi.mock('@/api/canonical-protocol', () => ({
  observeCanonicalAdmissions: (observer: (admission: string, status: string, submission?: string) => void) => {
    observers.add(observer)

    return () => observers.delete(observer)
  }
}))

// A split tile's chat lives on another connection (conn-b) than the focused gateway: its voice
// request's receipt and cancel go where its submit went, never through the focused gateway, and
// keep that route even once the chat's owner reads differently (a retry).
it("a live request's receipt and cancel go to the connection its submit used", async () => {
  owner.route = { connectionId: 'conn-b', profile: 'work' }
  const focused = vi.fn(async () => ({})) as unknown as GatewayRequester
  const { result } = renderHook(() => useLiveVoiceAdmissions('s-tile', focused, false))

  // A spoken cancel on the tile's chat goes to its owner (conn-b), not the focused gateway.
  await act(async () => {
    await result.current.cancelAdmission('adm-0')
  })

  expect(focused).not.toHaveBeenCalled()
  expect(routed.splice(0)).toEqual([
    {
      method: 'prompt.cancel',
      owner: { connectionId: 'conn-b', profile: 'work' },
      params: { admission_id: 'adm-0', session_id: 's-tile' }
    }
  ])

  // An admitted request keeps the route its submit used, even once the chat's owner reads differently.
  await act(async () => {
    await result.current.send(async submissionId => {
      observers.forEach(observer => observer('adm-1', 'queued', submissionId))

      return true
    })
  })

  owner.route = { connectionId: 'conn-a', profile: 'default' }
  await act(async () => {
    await result.current.admissionStatus('adm-1')
    await result.current.admissionStatus('adm-1')
  })

  expect(focused).not.toHaveBeenCalled()
  expect(routed).toEqual([
    {
      method: 'prompt.receipt',
      owner: { connectionId: 'conn-b', profile: 'work' },
      params: { admission_id: 'adm-1', session_id: 's-tile' }
    },
    {
      method: 'prompt.receipt',
      owner: { connectionId: 'conn-b', profile: 'work' },
      params: { admission_id: 'adm-1', session_id: 's-tile' }
    }
  ])

  routed.length = 0
  const connB = { connectionId: 'conn-b', profile: 'work' }
  const connA = { connectionId: 'conn-a', profile: 'default' }
  const routeOf = () => routed.splice(0).map(entry => entry.owner)

  // Settled (the receipt reads terminal): its route is released, so a later read goes by the chat's
  // owner as it is now.
  replies.push({ status: 'terminal' })
  await act(async () => {
    await result.current.admissionStatus('adm-1')
    await result.current.cancelAdmission('adm-1')
  })

  expect(routeOf()).toEqual([connB, connA])

  // A failed cancel keeps the route for its Retry; a successful one releases it.
  owner.route = connB
  await act(async () => {
    await result.current.send(async submissionId => {
      observers.forEach(observer => observer('adm-2', 'queued', submissionId))

      return true
    })
  })
  owner.route = connA
  replies.push(new Error('gateway unavailable'))
  await act(async () => {
    await result.current.cancelAdmission('adm-2')?.catch(() => undefined)
    await result.current.cancelAdmission('adm-2')
    await result.current.cancelAdmission('adm-2')
  })

  expect(routeOf()).toEqual([connB, connB, connA])
})
