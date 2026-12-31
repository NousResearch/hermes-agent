import { cleanup } from '@testing-library/react'
import { afterEach, beforeEach, expect, it } from 'vitest'

import { sessionRoute } from '@/app/routes'
import { $routeRequest } from '@/store/recovery-requests'
import { noteSentSubmission } from '@/store/sent-submissions'

import { renderMessageStream } from './test-harness'

// A reply typed into a scheduled job's chat runs in a new chat the gateway names on `message.complete`
// (gateway/session_cron_fork.py). The window that typed it follows, but only from the job's own chat.

const JOB = 'job-chat'
const OWNER = { connectionId: 'studio', profile: 'work' }
const SENT = 'sent-1'

const replyTurn = (shown: string) => {
  const stream = renderMessageStream(shown)
  const start = () =>
    stream.handleEvent({
      payload: { turn_id: `turn-${SENT}`, user_submission_id: SENT, user_text: 'approve' },
      session_id: JOB,
      type: 'message.start'
    })
  const complete = () =>
    stream.handleEvent({
      payload: { continued_session_id: 'new-chat', status: 'complete', text: 'Continuing in a new chat' },
      session_id: JOB,
      type: 'message.complete'
    })

  return { complete, start }
}

beforeEach(() => $routeRequest.set(null))

afterEach(() => {
  cleanup()
  window.location.hash = ''
})

it('opens the new chat on the connection and profile that own the job', () => {
  window.location.hash = `#${sessionRoute(JOB, OWNER)}`
  noteSentSubmission(SENT)
  const turn = replyTurn(JOB)
  turn.start()
  turn.complete()

  expect($routeRequest.get()?.path).toBe(sessionRoute('new-chat', OWNER))
})

it('leaves another window showing the job chat where it is', () => {
  window.location.hash = `#${sessionRoute(JOB, OWNER)}`
  const turn = replyTurn(JOB) // this window never sent SENT
  turn.start()
  turn.complete()

  expect($routeRequest.get()).toBeNull()
})

it('follows once: a replayed completion of the same turn does not navigate again', () => {
  window.location.hash = `#${sessionRoute(JOB, OWNER)}`
  noteSentSubmission(SENT)
  const turn = replyTurn(JOB)
  turn.start()
  turn.complete()
  $routeRequest.set(null)
  turn.complete()

  expect($routeRequest.get()).toBeNull()
})

it.each([
  ['another chat is on screen', 'other-chat', sessionRoute('other-chat')],
  ['Settings covers the job chat', JOB, '/settings']
])('stays put when %s', (_label, shown, route) => {
  window.location.hash = `#${route}`
  noteSentSubmission(SENT)
  const turn = replyTurn(shown)
  turn.start()
  turn.complete()

  expect($routeRequest.get()).toBeNull()
})
