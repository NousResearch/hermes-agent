// @vitest-environment jsdom
import { GatewayReauthRequiredError } from '@hermes/shared'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { forgetLocateSupport } from '@/api/locate-sessions'
import { getProfiles } from '@/api/profiles'
import { probeStoredSession } from '@/app/session/hooks/use-session-actions/utils'
import type { ProfileInfo, SessionInfo } from '@/types/hermes'

import { stashSessionDraft, takeSessionDraft } from './composer'
import { __runDeadSessionPrunePass, resetDeadSessionPrune } from './dead-session-prune'
import { $pinnedSessionIds } from './layout'
import { readPendingSubmissions, trackPendingSubmission } from './pending-submissions'
import { $activeGatewayProfile, $profiles } from './profile'
import { $sessions, forgetSessionOwnerHintsForConnection, setSessionOwnerHint } from './session'
import { $sessionTiles } from './session-states'

const LOCATE = '/api/profiles/sessions/locate'
const AGENTS = ['default', ...'atlas birch cedar delta ember flint grove harbor sage'.split(' ')]
const MORE_AGENTS = [...AGENTS, ...'iris juniper kestrel linden maple nova orchid pine quill river'.split(' ')]
const GONE = '404: {"detail":"Session not found"}'

const agent = (name: string) => ({ is_default: name === 'default', name, path: name }) as ProfileInfo

/** Which agents hold each chat on the machine in front, and on the one named `studio`. */
let held: Record<string, string[]>
let heldOnStudio: Record<string, string[]>
/** Agents whose store cannot be read. */
let broken: string[]
/** Agents whose store lags this version: only a read by id brings it up to date. */
let lagging: string[]
/** Agents the gateway serves. */
let served: string[]
/** An older gateway has no such route and does not claim one. */
let hasRoute: boolean
let locateError: Error | null
/** What answers every request instead of the gateway. */
let proxy: Error | null
/** What refuses the requests of one machine only. */
let refuses: (request: Request) => boolean
let beforeAnswer: () => void
let calls: string[]

interface Request {
  body?: { ids: string[]; rows?: boolean }
  connectionId?: string
  path: string
}

// Flags as the gateway answers them by id: SQLite's numbers.
const row = (id: string, profile: string) =>
  ({ archived: 0, id, message_count: 1, pinned: 0, profile, title: `${profile} copy` }) as unknown as SessionInfo

function locate({ ids, rows }: { ids: string[]; rows?: boolean }) {
  const unread = [...broken, ...lagging]
  const agents = served.filter(candidate => !unread.includes(candidate))

  const found = Object.fromEntries(
    ids.flatMap(id => {
      const holders = agents.filter(candidate => held[id]?.includes(candidate))

      return holders.length ? [[id, holders]] : []
    })
  )

  beforeAnswer()

  return {
    agents,
    errors: unread.map(profile => ({ error: 'busy', profile })),
    found,
    missing: unread.length ? [] : ids.filter(id => !found[id]),
    ...(rows && {
      rows: Object.fromEntries(
        Object.entries(found).map(([id, holders]) => [
          id,
          Object.fromEntries(holders.map(name => [name, row(id, name)]))
        ])
      )
    })
  }
}

const api = vi.fn(async (request: Request) => {
  const url = new URL(request.path, 'http://gateway')
  const name = url.searchParams.get('profile') ?? 'default'
  calls.push(request.connectionId ? `${request.connectionId} ${request.path}` : request.path)

  if (proxy || refuses(request)) {
    throw proxy ?? new Error('403: blocked')
  }

  if (url.pathname === '/api/profiles') {
    return { profiles: AGENTS.map(agent), ...(hasRoute && { locate_sessions: true }) }
  }

  if (url.pathname === LOCATE) {
    if (locateError || !hasRoute) {
      throw locateError ?? new Error('405: {"detail":"Method Not Allowed"}')
    }

    return locate(request.body!)
  }

  if (broken.includes(name)) {
    throw new Error('503: {"detail":"Session store is busy"}')
  }

  if (!served.includes(name)) {
    throw new Error(`404: {"detail":"Profile '${name}' does not exist."}`)
  }

  lagging = lagging.filter(candidate => candidate !== name)

  const id = decodeURIComponent(url.pathname.split('/').pop() ?? '')
  const store = request.connectionId === 'studio' ? heldOnStudio : held

  if (!store[id]?.includes(name)) {
    throw new Error(GONE)
  }

  return row(id, name)
})

/** The app read its agent list, which is where a gateway says that it can locate chats. */
async function loadAgents(count = AGENTS.length) {
  served = MORE_AGENTS.slice(0, count)
  $profiles.set(served.map(agent))
  await getProfiles()
  calls = []
}

async function opened(id: string) {
  const probe = await probeStoredSession(id)
  $sessions.set([])

  return probe.status === 'found' ? probe.session.profile : probe.status
}

async function swept(...pins: string[]) {
  resetDeadSessionPrune()
  $pinnedSessionIds.set(pins)
  calls = []
  await __runDeadSessionPrunePass()

  return calls.length
}

const reads = (id: string, ...agents: string[]) => agents.map(name => `/api/sessions/${id}?profile=${name}`)

beforeEach(async () => {
  window.localStorage.clear()
  document.documentElement.dataset.hermesDesktopHost = 'browser'
  vi.stubGlobal('hermesDesktop', { api })
  held = {}
  heldOnStudio = {}
  broken = []
  lagging = []
  refuses = () => false
  hasRoute = true
  locateError = null
  proxy = null
  beforeAnswer = () => {}
  calls = []
  forgetLocateSupport()
  resetDeadSessionPrune()
  $activeGatewayProfile.set('default')
  $sessions.set([])
  $sessionTiles.set([])
  $pinnedSessionIds.set([])
  await loadAgents()
})

afterEach(() => {
  delete document.documentElement.dataset.hermesDesktopHost
  $pinnedSessionIds.set([])
  $sessionTiles.set([])
  $profiles.set([])
  forgetSessionOwnerHintsForConnection('studio')
  forgetSessionOwnerHintsForConnection('local')
  vi.unstubAllGlobals()
})

describe('requests of one clean-up and one restore', () => {
  // [held by the first agent, one deleted, three deleted, restore of a deleted chat, of the second agent's]
  const main = (agents: number) => [1, 1 + agents, 3 * (1 + agents), agents, Math.min(2, agents)]

  const measure = async (agents: number) => {
    await loadAgents(agents)
    held = { mine: ['default'], second: ['atlas'] }
    const pins = [await swept('mine'), await swept('gone'), await swept('a', 'b', 'c')]
    calls = []
    await opened('gone')
    const restore = calls.length
    calls = []
    await opened('second')

    return [...pins, restore, calls.length]
  }

  it.each([
    [1, [1, 2, 1, 1, 1]],
    [5, [1, 2, 1, 2, 2]],
    [20, [1, 2, 1, 2, 2]]
  ])('are never more than before with %i agents', async (agents, expected) => {
    const counts = await measure(agents)

    expect(counts).toEqual(expected)
    counts.forEach((count, cell) => expect(count).toBeLessThanOrEqual(main(agents)[cell]))
  })

  it.each([1, 5, 20])('are the same as before with %i agents on native Desktop and an older gateway', async agents => {
    document.documentElement.dataset.hermesDesktopHost = 'electron'
    expect(await measure(agents)).toEqual(main(agents))

    document.documentElement.dataset.hermesDesktopHost = 'browser'
    hasRoute = false
    expect(await measure(agents)).toEqual(main(agents))
  })
})

describe('the clean-up of chats no list names', () => {
  it('asks once for every chat, whoever holds it, and keeps what exists', async () => {
    held = { hidden: ['sage'], mine: ['default'] }
    stashSessionDraft('hidden', 'unsent words', [])

    expect(await swept('hidden', 'orphan', 'mine')).toBe(1)
    expect($pinnedSessionIds.get()).toEqual(['hidden', 'mine'])
    expect(takeSessionDraft('hidden').text).toBe('unsent words')
  })

  it('asks an agent whose store lags this version once by id, and takes its answer', async () => {
    held = { theirs: ['cedar'] }
    lagging = ['cedar']

    expect(await swept('a', 'theirs', 'b')).toBe(3)
    expect(calls).toEqual([LOCATE, ...reads('a', 'cedar'), LOCATE])
    expect($pinnedSessionIds.get()).toEqual(['theirs'])

    lagging = ['cedar', 'sage']
    expect(await swept('c')).toBe(4)
    expect(calls).toEqual(['/api/sessions/c', LOCATE, ...reads('c', 'cedar', 'sage')])
    expect($pinnedSessionIds.get()).toEqual([])
  })

  it('splits what does not fit in one request', async () => {
    expect(await swept(...Array.from({ length: 201 }, (_, index) => `orphan-${index}`))).toBe(2)
    expect($pinnedSessionIds.get()).toEqual([])
  })

  it.each([
    ['one agent gives no answer', 2, () => (broken = ['cedar'])],
    ['an agent the app does not list gives no answer', 1, () => (lagging = ['left-over', 'cedar'])],
    ['the app lists an agent the gateway does not serve', 2, () => (served = AGENTS.slice(0, -1))],
    [
      'an agent the gateway does not serve is added while the answer is out',
      2,
      () => (beforeAnswer = () => $profiles.set([...AGENTS, 'new'].map(agent)))
    ],
    ['the agent list is emptied while the answer is out', 1, () => (beforeAnswer = () => $profiles.set([]))],
    ['the gateway is unreachable', 1, () => (proxy = new Error('fetch failed'))]
  ])('keeps everything when %s', async (_name, requests, arrange) => {
    arrange()

    expect(await swept('a', 'b', 'c')).toBe(requests)
    expect($pinnedSessionIds.get()).toEqual(['a', 'b', 'c'])
  })

  it('asks by id again when the gateway was replaced by an older one', async () => {
    hasRoute = false

    expect(await swept('a', 'b')).toBe(1 + 2 * (1 + AGENTS.length))
    expect($pinnedSessionIds.get()).toEqual([])
    expect(await swept('c', 'd')).toBe(2 * (1 + AGENTS.length))
  })

  it('looks where the chat was last seen first', async () => {
    held = { seen: ['sage'] }
    setSessionOwnerHint('seen', { connectionId: 'local', profile: 'sage' })

    expect(await swept('seen')).toBe(1)
    expect(calls).toEqual(reads('seen', 'sage'))
  })
})

describe('a chat last seen on another machine', () => {
  beforeEach(() => {
    heldOnStudio = { theirs: ['ember'] }
    setSessionOwnerHint('theirs', { connectionId: 'studio', profile: 'ember' })
  })

  it('is opened there, whatever the machine in front says', async () => {
    expect(await opened('theirs')).toBe('ember')
    expect(calls).toEqual(['studio /api/sessions/theirs?profile=ember'])
  })

  it('is not declared gone by the machine in front', async () => {
    await swept('theirs', 'orphan', 'orphan2')

    expect($pinnedSessionIds.get()).toEqual(['theirs'])
    expect(calls).toEqual([LOCATE, 'studio /api/sessions/theirs?profile=ember'])
  })
})

describe('a refusal of one machine', () => {
  const onStudio = ({ connectionId }: Request) => connectionId === 'studio'
  const ember = { connectionId: 'studio', profile: 'ember' }

  beforeEach(() => setSessionOwnerHint('theirs', ember))

  it('keeps the chats of that machine and still clears those of the machine in front', async () => {
    refuses = onStudio
    for (const more of ['theirs2', 'theirs3', 'theirs4', 'theirs5']) {
      setSessionOwnerHint(more, ember)
    }

    await swept('theirs', 'theirs2', 'theirs3', 'theirs4', 'theirs5', 'orphan')
    expect($pinnedSessionIds.get()).toEqual(['theirs', 'theirs2', 'theirs3', 'theirs4', 'theirs5'])
    // Four chats are looked for at a time; once refused, the fifth is not asked for.
    expect(calls.filter(call => call.startsWith('studio '))).toHaveLength(4)
    expect(calls).toHaveLength(6)
  })

  it.each([[['orphan']], [['orphan', 'orphan2']]])(
    'in front keeps %j and still clears those of the other',
    async pins => {
      refuses = request => !onStudio(request)

      await swept(...pins, 'theirs')
      expect($pinnedSessionIds.get()).toEqual(pins)
      expect(calls.filter(call => !call.startsWith('studio '))).toHaveLength(1)
    }
  )

  it('at the last question about an unsettled send keeps that send, and nothing else', async () => {
    const sent = ['theirs', 'theirs2', 'theirs3', 'theirs4']
    // The third read of the same agent is the one that asks for the send itself.
    refuses = request => onStudio(request) && calls.filter(call => call === `studio ${request.path}`).length > 2

    for (const id of sent) {
      setSessionOwnerHint(id, ember)
      trackPendingSubmission(id, { id: `sub-${id}`, status: 'queued', text: 'go' })
    }

    await swept(...sent, 'orphan', 'orphan2')
    expect($pinnedSessionIds.get()).toEqual(sent)
    sent.forEach(id => expect(Object.keys(readPendingSubmissions(id))).toEqual([`sub-${id}`]))
  })
})

describe('a refusal', () => {
  const refusals: [string, Error][] = [
    ['401', new Error('401: {"detail":"Unauthorized"}')],
    ['403', new Error('403: blocked')],
    ['429', new Error('429: slow down')],
    ['a proxy page', new Error('Hermes API returned HTML for /api/sessions/a')],
    ['a proxy 404 page', new Error('404: <!doctype html><title>Blocked</title>')],
    ['a new sign-in', new GatewayReauthRequiredError('Open a new launch link')]
  ]

  it.each(refusals)(
    '%s ends a clean-up and a restore at their first request and is not remembered',
    async (_n, error) => {
      proxy = error
      expect(await swept('a', 'b', 'c')).toBe(1)
      expect($pinnedSessionIds.get()).toEqual(['a', 'b', 'c'])
      expect(await swept('a')).toBe(1)
      calls = []
      expect(await opened('a')).toBe('inconclusive')
      expect(await opened('a')).toBe('inconclusive')
      expect(calls).toEqual(reads('a', 'default', 'default'))

      calls = []
      expect(await Promise.all([opened('a'), opened('b')])).toEqual(['inconclusive', 'inconclusive'])
      expect(calls).toEqual([LOCATE])

      proxy = null
      expect(await swept('a', 'b', 'c')).toBe(1)
      expect($pinnedSessionIds.get()).toEqual([])
    }
  )

  it.each(refusals)('%s ends them on an older gateway too', async (_name, error) => {
    hasRoute = false
    await loadAgents()
    proxy = error

    // Four chats are looked for at a time; nothing follows them.
    expect(await swept(...'abcdefgh')).toBeLessThanOrEqual(4)
    expect($pinnedSessionIds.get()).toHaveLength(8)
    calls = []
    expect(await opened('a')).toBe('inconclusive')
    expect(calls).toHaveLength(1)
  })

  it('of the second request ends them as well', async () => {
    locateError = new Error('403: blocked')

    expect(await swept('a')).toBe(2)
    expect($pinnedSessionIds.get()).toEqual(['a'])
    calls = []
    expect(await opened('a')).toBe('inconclusive')
    expect(calls).toEqual([...reads('a', 'default'), LOCATE])
  })
})

describe('a chat opened without its agent', () => {
  it('opens the active copy, else the first in the list, as before', async () => {
    held = { copied: ['sage', 'atlas'] }
    expect(await opened('copied')).toBe('atlas')
    expect(calls).toEqual([...reads('copied', 'default'), LOCATE])
    expect(await Promise.all([opened('copied'), opened('other')])).toEqual(['atlas', 'gone'])

    held.copied.push('default')
    expect(await opened('copied')).toBe('default')
  })

  it('shares one request among tabs restored together', async () => {
    const tabs = Array.from({ length: 10 }, (_, index) => `tab${index}`)
    held = Object.fromEntries(tabs.map((id, index) => [id, [AGENTS[index]]]))

    expect(await Promise.all(tabs.map(opened))).toEqual(AGENTS.slice(0, 10))
    expect(calls).toEqual([LOCATE])
  })

  it('still asks an agent whose chats could not be read before taking a later copy', async () => {
    held = { copied: ['atlas', 'sage'] }
    broken = ['atlas']
    beforeAnswer = () => (broken = [])

    expect(await opened('copied')).toBe('atlas')
  })

  it('is gone only when every agent answered', async () => {
    broken = ['ember']
    expect(await opened('gone')).toBe('inconclusive')

    broken = []
    expect(await opened('gone')).toBe('gone')

    lagging = ['ember']
    expect(await opened('gone')).toBe('gone')

    lagging = ['left-over']
    expect(await opened('gone')).toBe('inconclusive')
  })

  it('falls back to asking by id when the lookup fails for another reason', async () => {
    held = { mine: ['birch'] }
    locateError = new Error('500: {"detail":"Internal Server Error"}')

    expect(await opened('mine')).toBe('birch')
  })
})

it('takes over an unpin made on another device when it opens a chat, and sends no pin back', async () => {
  held = { theirs: ['ember'] }
  // A restarted app: the pin is only cached, not clicked.
  window.localStorage.setItem('hermes.desktop.pinnedSessions', JSON.stringify(['theirs']))
  vi.resetModules()
  const { $pinnedSessionIds: pins } = await import('./layout')
  const { $profiles: agents } = await import('./profile')
  const { setConnection } = await import('./session')
  const { watchSessionPins } = await import('./session-pin-sync')
  const { getProfiles: loadProfiles } = await import('@/api/profiles')
  const { probeStoredSession: probe } = await import('@/app/session/hooks/use-session-actions/utils')

  watchSessionPins()
  setConnection({ mode: 'local' } as never)
  agents.set((await loadProfiles()).profiles)
  calls = []
  expect(pins.get()).toEqual(['theirs'])

  expect(await probe('theirs')).toMatchObject({ session: { archived: false, pinned: false }, status: 'found' })
  await new Promise(resolve => setTimeout(resolve, 50))

  expect(pins.get()).toEqual([])
  expect(calls).toEqual([...reads('theirs', 'default'), LOCATE])
})
