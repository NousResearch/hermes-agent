// @vitest-environment jsdom
/** The Library past its recent window, and the gateway-kept items, over the real REST client: only the desktop
 *  bridge is replaced, by a small gateway that answers the routes as the backend does. */
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { resetLibraryItemsCapability } from '@/hermes'

import { $itemHistory, _resetItemHistoryForTests, loadOlderItems, refreshAllItems } from './item-history'
import { $itemIndex, _resetItemIndexForTests } from './item-index'
import { $removedSessionIds } from './session-removal'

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
  const state = { asked: 0, listFails: false }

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

      if (state.listFails && offset > 0) {
        throw new Error('offline')
      }

      const rows = chats.slice(offset, offset + Number(url.searchParams.get('limit')))

      return {
        errors: [],
        sessions: rows.map(chat => ({
          id: chat.id,
          last_active: 10_000 - Number(chat.id.slice(1)),
          message_count: chat.revision,
          profile: 'default',
          title: chat.id
        })),
        total: chats.length
      }
    }

    if (leaf === 'library-items') {
      return items(id, request)
    }

    if (leaf === 'messages') {
      reads.push(id)

      if (broken.has(id)) {
        throw new Error('unreadable')
      }

      return {
        messages: [{ content: `MEDIA:/work/${id}-v${chats.find(chat => chat.id === id)?.revision}.md`, id: 1, role: 'assistant', timestamp: 500 }],
        pagination: { limit: 500, offset: 0, order: 'oldest', returned: 1 },
        session_id: id
      }
    }

    return {}
  }

  vi.stubGlobal('hermesDesktop', { api })

  return { broken, chats, kept, reads, state }
}

/** Another browser: nothing in memory or storage. */
function freshClient() {
  _resetItemIndexForTests()
  _resetItemHistoryForTests()
  window.localStorage.clear()
}

const history = () => $itemHistory.get().local
const recent = () => Object.values($itemIndex.get().local?.snapshot.chats ?? {})
const files = (chats: Array<{ items: Array<{ value: string }> }>) => chats.flatMap(chat => chat.items.map(item => item.value))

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
