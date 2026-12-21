// @vitest-environment jsdom
import { act, renderHook } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import type { GatewayRequester } from '@/app/contrib/types'
import type * as SessionRequestRouter from '@/store/session-request-router'
import type { SessionOwnerScope } from '@/store/session-request-router'
import type * as SessionStates from '@/store/session-states'

import { type LiveAdmission, useLiveVoiceAdmissions } from './live-voice-admissions'

// What `knownOwnerForSession` resolves right now (the submit path's resolver).
const owner = vi.hoisted(() => ({ now: undefined as unknown }))
const routed = vi.hoisted(() => [] as { method: string; owner: unknown; session: unknown }[])
// The next routed requests fail with these, then answer a queued receipt.
const failures = vi.hoisted(() => [] as Error[])
const observers = vi.hoisted(
  () => new Set<(admission: string, status: string, submission?: string, session?: string) => void>()
)

vi.mock('@/store/session-states', async importOriginal => ({
  ...(await importOriginal<typeof SessionStates>()),
  knownOwnerForSession: () => owner.now
}))

vi.mock('@/store/session-request-router', async importOriginal => ({
  ...(await importOriginal<typeof SessionRequestRouter>()),
  requestForSessionProfile: vi.fn(
    async (route: unknown, _ambient: unknown, method: string, params: { session_id?: string }) => {
      routed.push({ method, owner: route, session: params.session_id })
      const failure = failures.shift()

      if (failure) {
        throw failure
      }

      return { status: 'queued' }
    }
  )
}))

vi.mock('@/api/canonical-protocol', () => ({
  observeCanonicalAdmissions: (
    observer: (admission: string, status: string, submission?: string, session?: string) => void
  ) => {
    observers.add(observer)

    return () => observers.delete(observer)
  }
}))

afterEach(() => {
  routed.length = 0
  failures.length = 0
})

const connA = { connectionId: 'conn-a', profile: 'default' }
const connB = { connectionId: 'conn-b', profile: 'work' }

interface RouteCase {
  /** The chat the composer is on when the request is spoken (null: a fresh draft). */
  chat: null | string
  /** The session the owner acks the submit on (a fresh draft's is the one the send created). */
  acked: string
  /** The chat's owner as known before the submit, and once the submit learned it. */
  before: SessionOwnerScope
  after: SessionOwnerScope
  gateway?: boolean
  refused?: boolean
  /** A first cancel fails, the call hangs up and the chat's owner reads differently; then Retry. */
  hangUpRetry?: boolean
  /** The chat's owner as it reads after the ack, before the send resolves (journal retirement). */
  afterAck?: SessionOwnerScope
  expected: { owner: unknown; session: string }[]
}

const onB = (session: string) => [{ owner: connB, session }]

// A live voice request's receipt and cancel (every Retry included) go to the session and owner route
// its own submit was acked on, resolved at the ack (an exact route learned during the submit wins),
// never through the focused gateway. With no route (no gateway, a refused send) none is sent.
it.each<[string, RouteCase]>([
  ['exact route', { acked: 's-tile', after: connB, before: connB, chat: 's-tile', expected: onB('s-tile') }],
  ['fresh draft', { acked: 's-new', after: connB, before: undefined, chat: null, expected: onB('s-new') }],
  ['unknown -> exact', { acked: 's-tile', after: connB, before: undefined, chat: 's-tile', expected: onB('s-tile') }],
  ['bare profile -> exact', { acked: 's-tile', after: connB, before: 'work', chat: 's-tile', expected: onB('s-tile') }],
  [
    'owner changes between the ack and the send resolving',
    { acked: 's-tile', after: connB, afterAck: connA, before: connB, chat: 's-tile', expected: onB('s-tile') }
  ],
  ['no gateway', { acked: 's-tile', after: connB, before: connB, chat: 's-tile', expected: [], gateway: false }],
  ['refused', { acked: 's-tile', after: connB, before: connB, chat: 's-tile', expected: [], refused: true }],
  [
    'hang-up, then Retry of a failed cancel',
    {
      acked: 's-tile',
      after: connB,
      before: connB,
      chat: 's-tile',
      expected: [...onB('s-tile'), ...onB('s-tile')],
      hangUpRetry: true
    }
  ]
])('a live request is read and cancelled on its own route: %s', async (_name, routeCase) => {
  owner.now = routeCase.before
  const focused = vi.fn(async () => ({})) as unknown as GatewayRequester

  const hook = renderHook(
    ({ active }: { active: boolean }) =>
      useLiveVoiceAdmissions(routeCase.chat, routeCase.gateway === false ? undefined : focused, active),
    { initialProps: { active: true } }
  )

  const sent: { admitted: LiveAdmission } = { admitted: false }
  await act(async () => {
    sent.admitted = await hook.result.current.send(async submissionId => {
      // The submit learns the session's exact owner before it is acked.
      owner.now = routeCase.after
      observers.forEach(observer => observer('adm-1', 'queued', submissionId, routeCase.acked))

      if (routeCase.afterAck !== undefined) {
        owner.now = routeCase.afterAck
        await Promise.resolve()
      }

      return !routeCase.refused
    })
  })

  const route = sent.admitted ? sent.admitted.route : undefined
  // The request's own saved cancel (what a Retry calls), with the route it carries.
  const cancel = hook.result.current.cancelAdmission

  if (routeCase.hangUpRetry) {
    failures.push(new Error('gateway unavailable'))
    await act(async () => {
      await cancel('adm-1', route)?.catch(() => undefined)
    })
    hook.rerender({ active: false })
    owner.now = connA
  }

  await act(async () => {
    await cancel('adm-1', route)
  })

  expect(focused).not.toHaveBeenCalled()
  expect(routed.map(({ owner: to, session }) => ({ owner: to, session }))).toEqual(routeCase.expected)
})
