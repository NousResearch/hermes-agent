import { cleanup } from '@testing-library/react'
import { afterEach, beforeEach, expect, it } from 'vitest'

import { sessionRoute } from '@/app/routes'
import { $routeRequest } from '@/store/recovery-requests'

import { renderMessageStream } from './test-harness'

// A reply typed into a scheduled job's chat runs in a new chat the gateway names on `message.complete`
// (gateway/session_cron_fork.py). The window follows it, but only from the job's own chat.

const JOB = 'job-chat'
const OWNER = { connectionId: 'studio', profile: 'work' }

const finishReply = (shown: string) =>
  renderMessageStream(shown).handleEvent({
    payload: { continued_session_id: 'new-chat', status: 'complete', text: 'Continuing in a new chat' },
    session_id: JOB,
    type: 'message.complete'
  })

beforeEach(() => $routeRequest.set(null))

afterEach(() => {
  cleanup()
  window.location.hash = ''
})

it('opens the new chat on the connection and profile that own the job', () => {
  window.location.hash = `#${sessionRoute(JOB, OWNER)}`
  finishReply(JOB)

  expect($routeRequest.get()?.path).toBe(sessionRoute('new-chat', OWNER))
})

it.each([
  ['another chat is on screen', 'other-chat', sessionRoute('other-chat')],
  ['Settings covers the job chat', JOB, '/settings']
])('stays put when %s', (_label, shown, route) => {
  window.location.hash = `#${route}`
  finishReply(shown)

  expect($routeRequest.get()).toBeNull()
})
