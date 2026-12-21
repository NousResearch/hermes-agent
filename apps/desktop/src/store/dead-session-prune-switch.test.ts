// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection } from '@/api/client'
import { reloadPersistedDrafts, stashSessionDraft, takeSessionDraft } from '@/store/composer'
import { $queuedPromptsBySession, enqueueQueuedPrompt, getQueuedPrompts } from '@/store/composer-queue'
import { wipeSessionListsForGatewaySwitch } from '@/store/gateway-switch'
import { $pinnedSessionIds } from '@/store/layout'
import { $activeGatewayProfile, $profiles, refreshProfiles } from '@/store/profile'
import { $sessions, _resetSessionOwnerHintsForTests, setConnection } from '@/store/session'
import type { ProfileInfo, SessionInfo } from '@/types/hermes'

import { __runDeadSessionPrunePass, resetDeadSessionPrune } from './dead-session-prune'

// The other suites stub getSession. This one keeps the real request path
// (owner pin, connection routing) and fakes only the Electron transport, so it
// shows what reaches each gateway. A chat lives on 'local'; the window switches
// to 'remote-a', which answers every by-id read for it with the exact session
// 404 (#144702). The chat has no owner hint, as for a queue saved before hints
// existed or one whose hint was evicted.

type Request = { connectionId?: string; path: string; profile?: string }

const row = (id: string): SessionInfo =>
  ({ id, message_count: 1, source: 'cli', started_at: 0, title: id }) as SessionInfo

const profile = (name: string): ProfileInfo =>
  ({
    has_env: false,
    is_default: name === 'default',
    model: null,
    name,
    path: name,
    provider: null,
    skill_count: 0
  }) as ProfileInfo

let ambient = 'local'
const sessionReads: Request[] = []

const api = vi.fn(async (request: Request) => {
  if (request.path === '/api/profiles') {
    return { profiles: [profile('default'), profile('work')] }
  }

  sessionReads.push({ connectionId: request.connectionId ?? ambient, path: request.path, profile: request.profile })

  if ((request.connectionId ?? ambient) === 'local' && request.path.startsWith('/api/sessions/local-chat')) {
    return row('local-chat')
  }

  throw new Error('404: {"detail":"Session not found"}')
})

beforeEach(() => {
  window.localStorage.clear()
  ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = { api, logLine: vi.fn() }
  reloadPersistedDrafts()
  _resetSessionOwnerHintsForTests({ storage: true })
  api.mockClear()
  sessionReads.length = 0
  ambient = 'local'
  setApiRequestConnection(null)
  setConnection({ connectionId: 'local', mode: 'local', baseUrl: 'http://localhost' } as never)
  $sessions.set([row('local-chat')])
  $pinnedSessionIds.set([])
  $queuedPromptsBySession.set({})
  $profiles.set([profile('default'), profile('work')])
  $activeGatewayProfile.set('default')
  resetDeadSessionPrune()
})

afterEach(() => {
  $sessions.set([])
  $pinnedSessionIds.set([])
  $queuedPromptsBySession.set({})
})

describe('dead-session prune after a gateway switch, through the real request path', () => {
  it("keeps the previous gateway's queued prompt and draft, and never asks the new gateway about them", async () => {
    enqueueQueuedPrompt('local-chat', { text: 'unsent follow-up', attachments: [] })
    stashSessionDraft('local-chat', 'unsent draft', [])

    wipeSessionListsForGatewaySwitch()
    ambient = 'remote-a'
    setApiRequestConnection('remote-a')
    setConnection({ connectionId: 'remote-a', mode: 'remote', baseUrl: 'https://remote.example' } as never)
    await refreshProfiles()
    // A pin of the new gateway that is gone there: proves the pass ran.
    $pinnedSessionIds.set(['remote-gone'])
    $sessions.set([row('remote-chat')])

    await __runDeadSessionPrunePass()

    expect($pinnedSessionIds.get()).toEqual([])
    expect(getQueuedPrompts('local-chat').map(entry => entry.text)).toEqual(['unsent follow-up'])
    expect(takeSessionDraft('local-chat').text).toBe('unsent draft')
    expect(sessionReads.filter(read => read.path.includes('local-chat'))).toEqual([])
  })
})
