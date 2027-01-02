// @vitest-environment jsdom
/** The Library past its recent window, and the gateway-kept items, over the real REST client: only the desktop
 *  bridge is replaced, by a small gateway that answers the routes as the backend does. */
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { resetLibraryItemsCapability } from '@/hermes'

import {
  $itemHistory,
  _resetItemHistoryForTests,
  forgetItemHistoryOwner,
  loadOlderItems,
  refreshAllItems
} from './item-history'
import { resetItemHistory } from './item-history-reset'
import { $itemIndex, _resetItemIndexForTests } from './item-index'
import { $removedSessionIds, tombstoneSessions, untombstoneSessions } from './session-removal'

interface Kept {
  indexed_count?: number
  items: unknown[]
  last_row_id?: number
  revision: string
}

/** A gateway with `count` chats, newest first, each naming one file. */
function gateway(count: number, { keepsItems = true } = {}) {
  const chats = Array.from({ length: count }, (_, index) => ({ id: `c${index}`, revision: 1 }))
  const kept = new Map<string, Kept>()
  const reads: string[] = []
  const broken = new Set<string>()
  const oneShots = new Set<string>()
  const holds = new Map<string, { promise: Promise<void>; release: () => void; started: boolean }>()
  const pageHolds = new Map<number, { promise: Promise<void>; release: () => void; started: boolean }>()
  const state = { asked: 0, listFails: false, lists: 0, recentFails: false, recentPartial: false }

  const items = (id: string, request: { body?: unknown; method?: string }) => {
    state.asked += 1

    if (!keepsItems) {
      throw new Error('404: {"detail":"No such API endpoint: /api/sessions"}')
    }

    const revision = `r${chats.find(chat => chat.id === id)?.revision}`

    if (request.method === 'PUT') {
      kept.set(id, request.body as Kept)

      return { stored: true }
    }

    const entry = kept.get(id)

    return entry?.revision === revision ? { ...entry, revision } : { items: null, revision }
  }

  const api = async (request: { body?: unknown; method?: string; path: string }) => {
    const url = new URL(request.path, 'http://gateway')
    const [, , , id = '', leaf] = url.pathname.split('/')

    if (url.pathname === '/api/profiles/sessions') {
      const offset = Number(url.searchParams.get('offset'))
      state.lists += 1

      const gate = pageHolds.get(offset)

      if (gate) {
        gate.started = true
        await gate.promise
      }

      if ((state.listFails && offset > 0) || (state.recentFails && offset === 0)) {
        throw new Error('offline')
      }

      const listed = chats.filter(chat => url.searchParams.get('include_internal') === '1' || !oneShots.has(chat.id))
      const rows = listed.slice(offset, offset + Number(url.searchParams.get('limit')))

      return {
        errors: state.recentPartial && offset === 0 ? [{ profile: 'design' }] : [],
        sessions: rows.map(chat => ({
          id: chat.id,
          last_active: 10_000 - Number(chat.id.slice(1)),
          message_count: chat.revision,
          profile: 'default',
          title: chat.id
        })),
        total: listed.length
      }
    }

    if (leaf === 'library-items') {
      return items(id, request)
    }

    if (leaf === 'messages') {
      reads.push(id)

      const held = holds.get(id)

      if (held) {
        held.started = true
        await held.promise
      }

      if (broken.has(id)) {
        throw new Error('unreadable')
      }

      return {
        messages: [
          {
            content: `MEDIA:/work/${id}-v${chats.find(chat => chat.id === id)?.revision}.md`,
            id: 1,
            role: 'assistant',
            timestamp: 500
          }
        ],
        pagination: { limit: 500, offset: 0, order: 'oldest', returned: 1 },
        session_id: id
      }
    }

    return {}
  }

  vi.stubGlobal('hermesDesktop', { api })

  const hold = (id: string) => {
    const { promise, resolve } = Promise.withResolvers<void>()
    const gate = { promise, release: resolve, started: false }
    holds.set(id, gate)

    return gate
  }

  const holdPage = (page: number) => {
    const { promise, resolve } = Promise.withResolvers<void>()
    const gate = { promise, release: resolve, started: false }
    pageHolds.set(page * 30, gate)

    return gate
  }

  return { broken, chats, hold, holdPage, holds, kept, oneShots, reads, state }
}

/** Another browser: nothing in memory or storage. */
function freshClient() {
  _resetItemIndexForTests()
  _resetItemHistoryForTests()
  window.localStorage.clear()
}

const history = () => $itemHistory.get().local
const recent = () => Object.values($itemIndex.get().local?.snapshot.chats ?? {})
const files = (chats: Array<{ items: Array<{ value: string }> }>) =>
  chats.flatMap(chat => chat.items.map(item => item.value))

beforeEach(() => {
  freshClient()
  resetLibraryItemsCapability()
})

afterEach(() => {
  vi.unstubAllGlobals()
  $removedSessionIds.set(new Set())
})

it('lists chats another client already read without their transcripts, and reads the one that changed', async () => {
  const served = gateway(30)

  await refreshAllItems()
  expect(served.reads).toHaveLength(30)
  await vi.waitFor(() => expect(served.kept.size).toBe(30))

  freshClient()
  served.reads.length = 0
  served.chats[3]!.revision = 2
  await refreshAllItems()

  expect(served.reads).toEqual(['c3'])
  expect(files(recent())).toHaveLength(30)
  expect(files(recent())).toContain('/work/c3-v2.md')
  expect(recent().find(chat => chat.sessionId === 'c4')?.items[0]).toMatchObject({
    href: expect.stringContaining('/work/c4-v1.md'),
    kind: 'file',
    label: 'c4-v1.md',
    sessionTitle: 'c4'
  })
})

it('reads transcripts from a gateway without kept items, asking it for them only at the start', async () => {
  const served = gateway(30, { keepsItems: false })

  await refreshAllItems()

  expect(files(recent())).toHaveLength(30)
  // The first reads run side by side; every later chat goes straight to its transcript.
  expect(served.state.asked).toBeLessThanOrEqual(6)
})

it('reaches older chats one page per ask, never on a refresh', async () => {
  const served = gateway(70)

  await refreshAllItems()
  expect(served.reads).toHaveLength(30)

  await loadOlderItems()
  expect(served.reads).toHaveLength(60)
  expect(files(Object.values(history()!.chats))).toContain('/work/c59-v1.md')
  expect(history()!.complete).toBe(false)

  await loadOlderItems()
  expect(served.reads).toHaveLength(70)
  expect(history()!.complete).toBe(true)

  // Eight new chats push eight others out of the recent window: they are found again among the older ones.
  served.reads.length = 0
  served.chats.unshift(...Array.from({ length: 8 }, (_, index) => ({ id: `c${100 + index}`, revision: 1 })))
  await refreshAllItems()
  const everything = new Set([...files(recent()), ...files(Object.values(history()!.chats))])
  expect(everything.size).toBe(78)
})

it('skips no chat when one-shot runs are among the recent ones', async () => {
  const served = gateway(40)
  served.oneShots.add('c5')

  await refreshAllItems()
  await loadOlderItems()

  expect(served.reads).toHaveLength(40)
})

it('keeps what it has when older chats fail, and asks for the same page again', async () => {
  const served = gateway(60)

  await refreshAllItems()
  served.state.listFails = true
  await loadOlderItems()
  expect(history()).toMatchObject({ loading: false, pages: 0 })
  expect(history()!.error).toBeTruthy()

  served.state.listFails = false
  served.broken.add('c45')
  await loadOlderItems()
  expect(history()!.error).toBeNull()
  expect(history()!.failures.map(failure => failure.session.id)).toEqual(['c45'])
  expect(Object.keys(history()!.chats)).toHaveLength(29)

  served.broken.clear()
  served.reads.length = 0
  await refreshAllItems()
  expect(served.reads).toEqual(['c45'])
  expect(history()!.failures).toEqual([])
  expect(Object.keys(history()!.chats)).toHaveLength(30)
})

it('drops an older chat the moment it is deleted here', async () => {
  gateway(40)
  await refreshAllItems()
  await loadOlderItems()

  $removedSessionIds.set(new Set(['c35']))
  expect(files(Object.values(history()!.chats))).not.toContain('/work/c35-v1.md')
})

it('reaches the chat an archived one moved into the recent window when it looks further', async () => {
  const served = gateway(31)

  await refreshAllItems()
  expect(files(recent())).not.toContain('/work/c30-v1.md')

  // Archived in the sidebar: the gateway's list closes up, so chat 31 is now the last of the first page.
  served.chats.splice(3, 1)
  $removedSessionIds.set(new Set(['c3']))
  await loadOlderItems()

  const reached = [...recent(), ...Object.values(history()!.chats)]
  expect(new Set(files(reached))).toEqual(new Set(served.chats.map(chat => `/work/${chat.id}-v1.md`)))
  expect(history()!.complete).toBe(true)
})

it('lists one page per load more and one pass over the loaded pages on a refresh', async () => {
  const served = gateway(100)

  await refreshAllItems()
  expect(served.state.lists).toBe(1)

  await loadOlderItems()
  expect(served.state.lists).toBe(3)
  await loadOlderItems()
  expect(served.state.lists).toBe(5)
  await loadOlderItems()
  expect(served.state.lists).toBe(7)
  expect(history()).toMatchObject({ complete: true, pages: 3 })

  // A refresh reads every loaded page once, so a loaded one is never abandoned unseen.
  await refreshAllItems()
  expect(served.state.lists).toBe(11)
})

it('never republishes a chat deleted while its older read is in flight, even after the hide is pruned', async () => {
  const served = gateway(40)

  await refreshAllItems()
  const gate = served.hold('c35')
  const loading = loadOlderItems()

  await vi.waitFor(() => expect(gate.started).toBe(true))
  // Deleted and rolled back while the transcript read is in flight: membership clears, the generation does not.
  tombstoneSessions(['c35'])
  untombstoneSessions(['c35'])
  expect($removedSessionIds.get().has('c35')).toBe(false)
  gate.release()
  await loading

  expect(files(Object.values(history()!.chats))).not.toContain('/work/c35-v1.md')
})

it('never publishes a read that lands after its connection endpoint moved', async () => {
  const served = gateway(40)

  await refreshAllItems()
  const gate = served.hold('c35')
  const loading = loadOlderItems()

  await vi.waitFor(() => expect(gate.started).toBe(true))
  // Settings → Gateway edited the endpoint; the id is unchanged but every list from the old backend is stale.
  forgetItemHistoryOwner('local')
  gate.release()
  await loading

  expect($itemHistory.get().local).toBeUndefined()
})

it('drops an older chat another browser deleted once its page is checked again', async () => {
  const served = gateway(40)

  await refreshAllItems()
  await loadOlderItems()
  expect(files(Object.values(history()!.chats))).toContain('/work/c35-v1.md')

  served.chats.splice(
    served.chats.findIndex(chat => chat.id === 'c35'),
    1
  )
  await refreshAllItems()

  expect(files(Object.values(history()!.chats))).not.toContain('/work/c35-v1.md')
})

it('finds the chats a burst of new ones pushed out of the window before the next page', async () => {
  const served = gateway(100)

  await refreshAllItems()
  await loadOlderItems()
  await loadOlderItems()
  await loadOlderItems()
  expect(history()!.pages).toBe(3)

  served.chats.unshift(...Array.from({ length: 40 }, (_, index) => ({ id: `c${100 + index}`, revision: 1 })))
  await refreshAllItems()

  const reached = new Set([...files(recent()), ...files(Object.values(history()!.chats))])
  expect(reached.size).toBe(140)
})

it('keeps a chat that a resumed one pushed onto the next page', async () => {
  const served = gateway(40)

  await refreshAllItems()
  await loadOlderItems()
  expect(files(Object.values(history()!.chats))).toContain('/work/c39-v1.md')

  // Another browser resumed c35: everything younger shifts one place, pushing c39 from page 1 onto page 2.
  served.chats.unshift(
    served.chats.splice(
      served.chats.findIndex(chat => chat.id === 'c35'),
      1
    )[0]!
  )
  await refreshAllItems()

  expect(files(Object.values(history()!.chats))).toContain('/work/c30-v1.md')
  expect(files(Object.values(history()!.chats))).toContain('/work/c39-v1.md')
})

it('clears the older history when the gateway switch wipe runs', async () => {
  gateway(40)
  await refreshAllItems()
  await loadOlderItems()
  expect(history()).toBeDefined()

  resetItemHistory()

  expect($itemHistory.get().local).toBeUndefined()
})

it('does not skip a chat a deletion shifted back onto the boundary page', async () => {
  const served = gateway(100)

  await refreshAllItems()
  await loadOlderItems()
  await loadOlderItems()
  expect(history()!.pages).toBe(2)

  // Archived on another client: everything younger shifts back one place, so c90 now ends page 2, not page 3.
  served.chats.splice(
    served.chats.findIndex(chat => chat.id === 'c36'),
    1
  )
  await loadOlderItems()

  expect(files(Object.values(history()!.chats))).toContain('/work/c90-v1.md')
})

it('drops a deleted chat even when another chat keeps the count the same', async () => {
  const served = gateway(40)

  await refreshAllItems()
  await loadOlderItems()
  expect(files(Object.values(history()!.chats))).toContain('/work/c35-v1.md')

  // Deleted on another client while a new chat took its place: the total never moved.
  served.chats.splice(
    served.chats.findIndex(chat => chat.id === 'c35'),
    1
  )
  served.chats.unshift({ id: 'c200', revision: 1 })
  await refreshAllItems()

  expect(files(Object.values(history()!.chats))).not.toContain('/work/c35-v1.md')
})

it('settles when the connection moves while a page is in flight', async () => {
  const served = gateway(40)

  await refreshAllItems()
  const gate = served.holdPage(1)
  const loading = loadOlderItems()

  await vi.waitFor(() => expect(gate.started).toBe(true))
  forgetItemHistoryOwner('local')
  gate.release()
  await loading

  expect($itemHistory.get().local).toBeUndefined()
})

it('does not sweep older pages when the recent list failed', async () => {
  const served = gateway(40)

  await refreshAllItems()
  await loadOlderItems()
  const saved = files(Object.values(history()!.chats))
  const lists = served.state.lists

  // The recent window is unknown: a resumed chat may have moved into it, so the older pages must not be swept.
  served.state.recentFails = true
  await refreshAllItems()

  expect(served.state.lists).toBe(lists + 1)
  expect($itemIndex.get().local?.error).toBeTruthy()
  expect(files(Object.values(history()!.chats))).toEqual(saved)
})

it('does not sweep older pages when only some recent profiles failed', async () => {
  const served = gateway(40)

  await refreshAllItems()
  await loadOlderItems()
  const historyBefore = files(Object.values(history()!.chats))
  const lists = served.state.lists

  // One profile's recent list failed while this one succeeded: the window is only partly known.
  served.state.recentPartial = true
  await refreshAllItems()
  served.state.recentPartial = false

  expect($itemIndex.get().local?.recentIncomplete).toBe(true)
  expect(served.state.lists).toBe(lists + 1)
  expect(files(Object.values(history()!.chats))).toEqual(historyBefore)
})
