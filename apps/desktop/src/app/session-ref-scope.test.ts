// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from 'vitest'

import { $cronSessions, $sessions } from '@/store/session'
import { makeSessionInfo } from '@/test/session-info'

import { sessionRefScope } from './session-ref-scope'

describe('sessionRefScope', () => {
  beforeEach(() => $sessions.set([makeSessionInfo({ connection_id: 'gw-a', id: 'source-chat', profile: 'default' })]))

  it('opens an unlisted link target on the backend of the chat that wrote it', () => {
    expect(sessionRefScope('unlisted-target', 'source-chat')?.ownerRoute).toEqual({
      connectionId: 'gw-a',
      profile: 'default'
    })
  })

  it('leaves a target that a list already names to the normal resolution', () => {
    $sessions.set([...$sessions.get(), makeSessionInfo({ connection_id: 'gw-b', id: 'listed', profile: 'default' })])

    expect(sessionRefScope('listed', 'source-chat')).toBeUndefined()
  })

  it('leaves a target that only the cron list names to the normal resolution', () => {
    $cronSessions.set([makeSessionInfo({ connection_id: 'gw-b', id: 'cron-run', profile: 'default' })])

    expect(sessionRefScope('cron-run', 'source-chat')).toBeUndefined()
  })
})
