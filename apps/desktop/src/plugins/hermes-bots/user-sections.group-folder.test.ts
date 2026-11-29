/**
 * A bot that joins a group chat lands in that group's folder (owner request):
 * the room's own folder when it is filed, else the one all its members share.
 * Only Unassigned bots move on their own; a bot filed elsewhere stays put.
 */

import { beforeEach, describe, expect, it, vi } from 'vitest'

const { saveBotMeta, storage } = vi.hoisted(() => ({
  saveBotMeta: vi.fn<(bot: { name: string }, patch: Record<string, unknown>) => Promise<unknown>>(),
  storage: new Map<string, unknown>()
}))

vi.mock('@hermes/plugin-sdk', async () => {
  const { atom } = await import('nanostores')

  return { atom, host: {} }
})

vi.mock('./data', async () => {
  const { atom } = await import('nanostores')
  const $botMeta = atom<Record<string, { sectionId?: null | string }>>({})
  const $lastRoster = atom<unknown[]>([])

  saveBotMeta.mockImplementation(async (bot: { name: string }, patch: Record<string, unknown>) => {
    $botMeta.set({ ...$botMeta.get(), [bot.name]: { ...$botMeta.get()[bot.name], ...patch } })

    return { serverOutcome: 'persisted', serverPersisted: true }
  })

  return {
    $botMeta,
    $lastRoster,
    botRosterKey: (bot: { connectionId?: string; name?: string }) =>
      `${bot?.connectionId || 'legacy'}::${bot?.name || 'default'}`,
    saveBotMeta
  }
})

vi.mock('./routing', () => ({
  botRosterMeta: (bot: { name: string }, meta: Record<string, unknown>) => meta[bot.name]
}))

vi.mock('./shared', () => ({
  getPluginCtx: () => ({
    storage: {
      get: (key: string, fallback: unknown) => (storage.has(key) ? storage.get(key) : fallback),
      set: (key: string, value: unknown) => storage.set(key, value)
    }
  })
}))

// './group-chat' is deliberately NOT mocked: filing must go through the real
// room-store path (atom + durable plugin-storage record), with only its
// externals (sdk, data, routing, shared) faked above.
import { $botMeta } from './data'
import { $groupChats } from './group-chat'
import type { RosterRow } from './types'
import { $botSections, fileJoinedBotsInGroupFolder, groupChatFolder } from './user-sections'

const bot = (name: string) => ({ name }) as RosterRow
const council = { id: 'council', name: 'The Council' }
const work = { id: 'work', name: 'Work' }

beforeEach(() => {
  storage.clear()
  $botMeta.set({})
  $botSections.set([council, work])
  $groupChats.set({})
  saveBotMeta.mockClear()
})

describe('groupChatFolder', () => {
  it("prefers the room's own folder over its members'", () => {
    $groupChats.set({ Council: { sectionId: 'work' } as never })
    $botMeta.set({ a: { sectionId: 'council' }, b: { sectionId: 'council' } })

    expect(groupChatFolder('Council', [bot('a'), bot('b')], $botSections.get(), $botMeta.get(), $groupChats.get())).toEqual(work)
  })

  it('falls back to the folder every member shares, and to nothing when they disagree or are unfiled', () => {
    $botMeta.set({ a: { sectionId: 'council' }, b: { sectionId: 'council' }, c: { sectionId: 'work' }, d: {} })

    const folder = (members: string[]) =>
      groupChatFolder('Council', members.map(bot), $botSections.get(), $botMeta.get(), $groupChats.get())

    expect(folder(['a', 'b'])).toEqual(council)
    expect(folder(['a', 'c'])).toBeNull()
    expect(folder(['a', 'd'])).toBeNull()
    expect(folder([])).toBeNull()
  })

  it('ignores a folder that no longer exists', () => {
    $groupChats.set({ Council: { sectionId: 'deleted' } as never })
    $botMeta.set({ a: { sectionId: 'deleted' } })

    expect(groupChatFolder('Council', [bot('a')], $botSections.get(), $botMeta.get(), $groupChats.get())).toBeNull()
  })
})

describe('fileJoinedBotsInGroupFolder', () => {
  it("moves an unfiled newcomer into the members' folder, carrying the folder name", async () => {
    $botMeta.set({ a: { sectionId: 'council' }, b: { sectionId: 'council' } })

    await fileJoinedBotsInGroupFolder('Council', [bot('new')], [bot('a'), bot('b')])

    expect(saveBotMeta).toHaveBeenCalledTimes(1)
    expect(saveBotMeta).toHaveBeenCalledWith(bot('new'), { sectionId: 'council', sectionName: 'The Council' })
  })

  it('moves a newcomer whose folder was deleted, but leaves one filed elsewhere on purpose', async () => {
    $botMeta.set({ a: { sectionId: 'council' }, ghost: { sectionId: 'deleted' }, filed: { sectionId: 'work' } })

    await fileJoinedBotsInGroupFolder('Council', [bot('ghost'), bot('filed')], [bot('a')])

    expect(saveBotMeta.mock.calls.map(([who]) => who.name)).toEqual(['ghost'])
  })

  it('writes nothing when the group has no folder', async () => {
    $botMeta.set({ a: { sectionId: 'council' }, b: {} })

    await fileJoinedBotsInGroupFolder('Council', [bot('new')], [bot('a'), bot('b')])

    expect(saveBotMeta).not.toHaveBeenCalled()
  })

  it('never fails the membership change when the layout write fails', async () => {
    $botMeta.set({ a: { sectionId: 'council' } })
    saveBotMeta.mockRejectedValueOnce(new Error('offline'))

    await expect(fileJoinedBotsInGroupFolder('Council', [bot('new')], [bot('a')])).resolves.toBeUndefined()
  })
})
