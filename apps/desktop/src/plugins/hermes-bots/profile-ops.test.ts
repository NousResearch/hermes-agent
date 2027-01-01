/**
 * Duplicating a bot: clone the profile (config/skills/SOUL/memory via
 * `clone_from`) and copy the LOOK, but never the things that belong to the
 * original — its canonical-chat pointer and its creation stamp.
 *
 * The name search is the other half. Candidates are `<base>-2`, `-3`, … and
 * the BASE is truncated to fit, never the suffix (#19): slicing the joined
 * string chops the "-2" off a max-length name, so the candidate collides with
 * the base forever and the search runs out at -99.
 */

import { beforeEach, describe, expect, it, vi } from 'vitest'

import { $botMeta } from './data'
import { duplicateBot } from './profile-ops'
import type { RosterRow } from './types'

const { ensureBotProfileMock, faceOnlyMock, hostMock, storageMock } = vi.hoisted(() => ({
  ensureBotProfileMock: vi.fn(async (bot: unknown) => bot),
  faceOnlyMock: vi.fn((_data: string) => false),
  hostMock: {
    dropLeftoverProfilePrefs: vi.fn(),
    request: vi.fn(),
    requestProfile: vi.fn(),
    state: { connectionId: { get: () => 'local' }, focusedSessionOwner: null, profile: { get: () => 'default' } }
  },
  storageMock: { get: vi.fn(), remove: vi.fn(), set: vi.fn() }
}))

vi.mock('@hermes/plugin-sdk', async () => {
  const { atom } = await import('nanostores')

  return {
    atom,
    forgetSessionUnread: vi.fn(),
    host: hostMock,
    queryClient: { invalidateQueries: vi.fn() },
    useQuery: vi.fn(),
    useValue: vi.fn()
  }
})

vi.mock('./shared', () => ({ getPluginCtx: () => ({ storage: storageMock }), ID: 'hermes-bots' }))
vi.mock('./avatar-image', () => ({ isBackfilledFacePng: (data: string) => faceOnlyMock(data) }))
vi.mock('./canonical-chat', () => ({ ensureBotProfile: ensureBotProfileMock }))

const calls: Array<{ method: string; params: Record<string, unknown> }> = []

beforeEach(() => {
  vi.clearAllMocks()
  faceOnlyMock.mockReturnValue(false)
  calls.length = 0
  $botMeta.set({})
  storageMock.remove.mockResolvedValue(undefined)
  storageMock.set.mockResolvedValue(undefined)
  hostMock.request.mockImplementation(async (method: string, params: Record<string, unknown>) => {
    calls.push({ method, params: structuredClone(params ?? {}) })

    // A save reads the bot's server namespace (profiles.list) before writing it.
    return method === 'profiles.list' ? { profiles: [{ name: 'researcher' }, { name: 'researcher-2' }] } : { ok: true }
  })
})

describe('duplicating a bot', () => {
  it('copies the look but neither the chat pointer nor the creation stamp', async () => {
    $botMeta.set({
      researcher: {
        chat: 'sess-source-forever',
        color: '#f97316',
        created: 1_700_000_000_000,
        image: 'data:image/png;base64,xx',
        shape: 'circle',
        title: 'Researcher'
      }
    })

    const name = await duplicateBot({ description: 'finds things', name: 'researcher' } as RosterRow, [
      { name: 'researcher' } as RosterRow
    ])

    expect(name).toBe('researcher-2')

    const clone = $botMeta.get()['researcher-2']

    expect(clone).toMatchObject({
      color: '#f97316',
      image: 'data:image/png;base64,xx',
      shape: 'circle',
      title: 'Researcher (copy)'
    })
    expect(clone.chat).toBeUndefined()
    expect(clone.created).toBeUndefined()

    expect(calls.find(call => call.method === 'profiles.create')?.params).toMatchObject({
      clone_from: 'researcher',
      name: 'researcher-2'
    })

    const configure = calls.filter(call => call.method === 'profiles.configure').at(-1)
    const uiMeta = (configure?.params.ui_meta as Record<string, Record<string, unknown>> | undefined)?.['hermes-bots']

    expect(uiMeta?.title).toBe('Researcher (copy)')
    expect(uiMeta?.chat).toBeUndefined()
    expect(uiMeta?.created).toBeUndefined()
  })

  it('walks past taken suffixes to the first free slot', async () => {
    const roster = ['ops', 'ops-2', 'ops-3'].map(name => ({ name }) as RosterRow)

    expect(await duplicateBot({ name: 'ops' } as RosterRow, roster)).toBe('ops-4')
  })

  it('truncates the BASE so a max-length name still gets a distinct suffix (#19)', async () => {
    const base = 'b'.repeat(64)

    const name = await duplicateBot({ name: base } as RosterRow, [{ name: base } as RosterRow])

    expect(name).toHaveLength(64)
    expect(name.endsWith('-2')).toBe(true)
    expect(name).not.toBe(base)
  })

  it('only collides against rows on the SAME connection', async () => {
    // A same-named bot on another gateway is a different agent entirely.
    const bot = {
      connectionId: 'vera',
      name: 'ops',
      route: { connectionId: 'vera', mode: 'remote', profile: 'ops', targetProfile: 'ops' },
      sourceScoped: true
    } as RosterRow

    const elsewhere = {
      connectionId: 'other',
      name: 'ops-2',
      route: { connectionId: 'other', mode: 'remote', profile: 'ops-2', targetProfile: 'ops-2' },
      sourceScoped: true
    } as RosterRow

    hostMock.requestProfile.mockResolvedValue({ ok: true })

    expect(await duplicateBot(bot, [bot, elsewhere])).toBe('ops-2')
  })

  // A create never lands on a live name, so prefs stored under the copy's name
  // were left by a deleted profile. The source keeps its own.
  it('drops the leftover prefs under the copy name once the create succeeded', async () => {
    await duplicateBot({ name: 'writer' } as RosterRow, [{ name: 'writer' } as RosterRow])

    expect(hostMock.dropLeftoverProfilePrefs.mock.calls).toEqual([['writer-2', undefined]])
  })

  it('names the connection the copy was created on', async () => {
    const bot = {
      connectionId: 'vera',
      name: 'ops',
      route: { connectionId: 'vera', mode: 'remote', profile: 'ops', targetProfile: 'ops' },
      sourceScoped: true
    } as RosterRow

    hostMock.requestProfile.mockResolvedValue({ ok: true })
    await duplicateBot(bot, [bot])

    expect(hostMock.dropLeftoverProfilePrefs.mock.calls).toEqual([['ops-2', 'vera']])
  })

  it('keeps every pref when the create fails', async () => {
    hostMock.request.mockImplementation(async (method: string) => {
      if (method === 'profiles.create') {
        throw new Error('disk full')
      }

      return { ok: true }
    })

    await expect(duplicateBot({ name: 'writer' } as RosterRow, [{ name: 'writer' } as RosterRow])).rejects.toThrow(
      'disk full'
    )
    expect(hostMock.dropLeftoverProfilePrefs).not.toHaveBeenCalled()
  })
})

/**
 * Roster avatar sync must stay on the ACTIVE gateway (#102978). Every row of
 * a local-primary roster is source-scoped, so routing `profiles.get_asset` /
 * `set_asset` per row through the (connectionId, profile) secondary dialed a
 * pooled backend for every registered profile on the first paint after
 * launch — 60 profiles against 3 slots, a queue that never drained. The
 * active gateway's `profiles.list` already read those directories; the asset
 * RPCs are the same reads, addressed by the row's backend name.
 */
describe('roster avatar sync (#102978)', () => {
  it('fetches has_avatar art through the active gateway, never a per-row secondary dial', async () => {
    const { pullServerAvatars } = await import('./profile-ops')
    hostMock.request.mockResolvedValue({ found: false })

    const roster = ['alpha', 'beta', 'gamma'].map(
      name =>
        ({
          connectionId: 'local',
          connectionKind: 'local',
          has_avatar: true,
          name,
          route: { connectionId: 'local', mode: 'local', profile: name, targetProfile: name },
          sourceScoped: true
        }) as RosterRow
    )

    pullServerAvatars(roster)
    await Promise.resolve()

    expect(hostMock.requestProfile).not.toHaveBeenCalled()
    expect(hostMock.request.mock.calls.map(([method, params]) => [method, params.name])).toEqual([
      ['profiles.get_asset', 'alpha'],
      ['profiles.get_asset', 'beta'],
      ['profiles.get_asset', 'gamma']
    ])
  })

  it('addresses an aliased row by its backend profile name', async () => {
    const { pullServerAvatars } = await import('./profile-ops')
    hostMock.request.mockResolvedValue({ found: false })

    pullServerAvatars([
      {
        connectionId: 'local',
        has_avatar: true,
        name: 'mara',
        route: { connectionId: 'local', mode: 'local', profile: 'mara', targetProfile: 'default' },
        sourceScoped: true
      } as RosterRow
    ])
    await Promise.resolve()

    expect(hostMock.requestProfile).not.toHaveBeenCalled()
    expect(hostMock.request).toHaveBeenCalledWith('profiles.get_asset', { asset: 'avatar', name: 'default' })
  })

  it('does not re-fetch a face-only raster on the next roster tick (#99336)', async () => {
    const { pullServerAvatars } = await import('./profile-ops')
    faceOnlyMock.mockReturnValue(true)
    hostMock.request.mockResolvedValue({ data: 'data:image/png;base64,AAAA', found: true })

    const row = {
      connectionId: 'local',
      has_avatar: true,
      name: 'secretary',
      route: { connectionId: 'local', mode: 'local', profile: 'secretary', targetProfile: 'secretary' },
      sourceScoped: true
    } as RosterRow

    pullServerAvatars([row])
    await vi.waitFor(() => expect(hostMock.request).toHaveBeenCalledTimes(1))
    // Let the first fetch settle (its in-flight guard clears in a finally) so
    // the second tick is decided by the memo, not by that guard.
    await new Promise(resolve => setTimeout(resolve, 0))
    pullServerAvatars([row])
    await new Promise(resolve => setTimeout(resolve, 0))

    expect(hostMock.request).toHaveBeenCalledTimes(1)
    // The raster is a notice-only copy of the live face, never parked on the roster.
    expect($botMeta.get()['local::secretary']?.image).toBeUndefined()
  })

  it('replaces a stale cached avatar once per launch, never over a save made during the read', async () => {
    const { pullServerAvatars } = await import('./profile-ops')
    const { noteBotMetaWrite } = await import('./data')
    const oldImage = 'data:image/png;base64,OLD'
    const newImage = 'data:image/png;base64,NEW'
    const savedImage = 'data:image/png;base64,SAVED'
    $botMeta.set({ 'local::writer': { image: oldImage } })
    hostMock.request.mockResolvedValue({ data: newImage, found: true })

    const rowFor = (name: string) =>
      ({
        connectionId: 'local',
        has_avatar: true,
        name,
        route: { connectionId: 'local', mode: 'local', profile: name, targetProfile: name },
        sourceScoped: true
      }) as RosterRow

    const reads = () => hostMock.request.mock.calls.filter(([method]) => method === 'profiles.get_asset').length

    pullServerAvatars([rowFor('writer')])
    await vi.waitFor(() => expect($botMeta.get()['local::writer']?.image).toBe(newImage))

    // The answered tick is remembered: the next roster tick must not refetch.
    await new Promise(resolve => setTimeout(resolve, 0))
    pullServerAvatars([rowFor('writer')])
    await new Promise(resolve => setTimeout(resolve, 0))
    expect(reads()).toBe(1)

    // A photo saved while the read is in flight outranks the read's answer.
    let answer: (value: unknown) => void = () => undefined
    hostMock.request.mockImplementationOnce(() => new Promise(resolve => (answer = resolve)))
    $botMeta.set({ ...$botMeta.get(), 'local::painter': { image: oldImage } })
    pullServerAvatars([rowFor('painter')])
    await vi.waitFor(() => expect(reads()).toBe(2))
    noteBotMetaWrite('local::painter')
    $botMeta.set({ ...$botMeta.get(), 'local::painter': { image: savedImage } })
    answer({ data: oldImage, found: true })
    await new Promise(resolve => setTimeout(resolve, 0))

    expect($botMeta.get()['local::painter']?.image).toBe(savedImage)

    // The dropped answer does not settle the row: the next pass reads again.
    hostMock.request.mockResolvedValueOnce({ data: savedImage, found: true })
    pullServerAvatars([rowFor('painter')])
    await vi.waitFor(() => expect(reads()).toBe(3))
  })

  it('retries a failed asset read instead of trusting the cached image', async () => {
    const { pullServerAvatars } = await import('./profile-ops')
    $botMeta.set({ 'local::flaky': { image: 'data:image/png;base64,OLD' } })
    hostMock.request.mockRejectedValueOnce(new Error('gateway hiccup')).mockResolvedValue({ found: false })

    const row = {
      connectionId: 'local',
      has_avatar: true,
      name: 'flaky',
      route: { connectionId: 'local', mode: 'local', profile: 'flaky', targetProfile: 'flaky' },
      sourceScoped: true
    } as RosterRow
    const reads = () => hostMock.request.mock.calls.filter(([method]) => method === 'profiles.get_asset').length

    pullServerAvatars([row])
    await vi.waitFor(() => expect(reads()).toBe(1))
    await new Promise(resolve => setTimeout(resolve, 0))

    pullServerAvatars([row])
    await vi.waitFor(() => expect(reads()).toBe(2))
    await new Promise(resolve => setTimeout(resolve, 0))

    // The second read answered "no asset": definitive, so the row settles.
    pullServerAvatars([row])
    await new Promise(resolve => setTimeout(resolve, 0))
    expect(reads()).toBe(2)
  })

  it('keeps pulled server avatars in memory without persisting data URLs to localStorage (#159315)', async () => {
    const { pullServerAvatars } = await import('./profile-ops')
    const photo = 'data:image/png;base64,SERVER_PHOTO'

    hostMock.request.mockResolvedValue({ data: photo, found: true })

    pullServerAvatars([
      {
        connectionId: 'local',
        has_avatar: true,
        name: 'hephaestus',
        route: { connectionId: 'local', mode: 'local', profile: 'hephaestus', targetProfile: 'hephaestus' },
        sourceScoped: true
      } as RosterRow
    ])

    await vi.waitFor(() => expect($botMeta.get()['local::hephaestus']?.image).toBe(photo))
    await new Promise(resolve => setTimeout(resolve, 0))
    expect(storageMock.set).not.toHaveBeenCalled()
    expect(storageMock.remove).not.toHaveBeenCalled()
  })

  it('reclaims a legacy disk-cached photo once profiles.get_asset returns the exact same bytes (#159315)', async () => {
    const { persistBotMetaSnapshot } = await import('./data')
    const { pullServerAvatars } = await import('./profile-ops')
    const photo = 'data:image/png;base64,LEGACY_PHOTO'

    $botMeta.set({ 'local::apollo': { image: photo, imageKind: 'photo', title: 'Apollo' } })
    await persistBotMetaSnapshot($botMeta.get(), true)
    const persisted = new Map(storageMock.set.mock.calls.map(([key, value]) => [key, value] as const))
    storageMock.get.mockImplementation((key: string) => persisted.get(key))
    storageMock.set.mockClear()

    hostMock.request.mockResolvedValue({ data: photo, found: true })

    pullServerAvatars([
      {
        connectionId: 'local',
        has_avatar: true,
        name: 'apollo',
        route: { connectionId: 'local', mode: 'local', profile: 'apollo', targetProfile: 'apollo' },
        sourceScoped: true
      } as RosterRow
    ])

    await vi.waitFor(() => expect(storageMock.set.mock.calls.some(([key]) => key === 'bot-meta-v2')).toBe(true))
    const v2Call = storageMock.set.mock.calls.findLast(([key]) => key === 'bot-meta-v2') as [
      string,
      Record<string, Record<string, unknown>>
    ]

    expect(v2Call[1]['local::apollo']).toEqual({ imageKind: 'photo', title: 'Apollo' })
    expect(Object.hasOwn(v2Call[1]['local::apollo'], 'image')).toBe(false)
    expect($botMeta.get()['local::apollo']?.image).toBe(photo)
  })
})

describe('avatar maintenance across windows', () => {
  const photo = 'data:image/png;base64,SERVER'
  const replacement = 'data:image/png;base64,LOCAL'
  const row = (name: string): RosterRow => ({
    connectionId: 'local',
    has_avatar: true,
    name,
    route: { connectionId: 'local', mode: 'local', profile: name, targetProfile: name },
    sourceScoped: true
  })

  async function launch(initial: Record<string, unknown>, multi = false) {
    vi.resetModules()
    const data = await import('./data')
    const ops = await import('./profile-ops')
    const disk = new Map<string, unknown>([
      ['bot-meta-v2', initial],
      ['bot-meta-v2-migrated', true],
      ['bot-meta-multi-machine', multi]
    ])
    storageMock.get.mockImplementation((key: string) => structuredClone(disk.get(key)))
    storageMock.set.mockImplementation((key: string, value: unknown) => {
      disk.set(key, structuredClone(value))
      return true
    })
    storageMock.remove.mockImplementation((key: string) => {
      disk.delete(key)
      return true
    })
    await data.migrateBotMeta(storageMock)
    hostMock.request.mockResolvedValue({ data: photo, found: true })

    return { data, disk, pull: ops.pullServerAvatars }
  }

  it('compacts matching bytes on the latest disk records without undoing edits, clears or deletions', async () => {
    const { disk, pull } = await launch({
      'local::changed': { image: photo },
      'local::cleared': { image: photo },
      'local::deleted': { image: photo },
      'local::renamed': { image: photo, title: 'Old' }
    })
    pull(['changed', 'cleared', 'deleted', 'renamed'].map(row))
    // Window B saves before window A's asset replies arrive.
    disk.set('bot-meta-v2', {
      'local::changed': { image: replacement },
      'local::cleared': { image: null },
      'local::renamed': { image: photo, title: 'New' },
      'local::added': { title: 'New bot' }
    })
    await new Promise(resolve => setTimeout(resolve, 0))
    expect(disk.get('bot-meta-v2')).toEqual({
      'local::changed': { image: replacement },
      'local::cleared': { image: null },
      'local::renamed': { title: 'New' },
      'local::added': { title: 'New bot' }
    })
  })

  it('caches a newly fetched multi-machine photo for restart without overriding another window', async () => {
    const { disk, pull } = await launch({ 'local::deleted': {}, 'local::cleared': {}, 'local::changed': {} }, true)
    pull(['new', 'deleted', 'cleared', 'changed'].map(row))
    disk.set('bot-meta-v2', {
      'local::changed': { image: replacement },
      'local::cleared': { image: null },
      'remote::other': { title: 'Other' }
    })
    await new Promise(resolve => setTimeout(resolve, 0))
    vi.resetModules()
    const reloaded = await import('./data')
    await reloaded.migrateBotMeta(storageMock)
    expect(reloaded.$botMeta.get()).toEqual({
      'local::changed': { image: replacement },
      'local::cleared': { image: null },
      'local::new': { image: photo },
      'remote::other': { title: 'Other' }
    })
    expect(disk.has('bot-meta')).toBe(false)
  })

  it('keeps the committed generation if a multi-machine cache write fails', async () => {
    const initial = { 'local::worker': { title: 'Worker' } }
    const { data, disk, pull } = await launch(initial, true)
    storageMock.set.mockReturnValueOnce(false)
    pull([row('worker')])
    await new Promise(resolve => setTimeout(resolve, 0))
    expect(storageMock.set).toHaveBeenCalledWith('bot-meta-v2', { 'local::worker': { image: photo, title: 'Worker' } })
    expect(disk.get('bot-meta-v2')).toEqual(initial)
    expect(disk.get('bot-meta-v2-migrated')).toBe(true)
    expect(data.$botMeta.get()['local::worker'].image).toBe(photo)
  })

  it('does not recreate a missing generation or fall back to v1 during migration', async () => {
    const { disk, pull } = await launch({}, true)
    disk.delete('bot-meta-v2-migrated')
    pull([row('worker')])
    await new Promise(resolve => setTimeout(resolve, 0))
    expect(storageMock.set).not.toHaveBeenCalled()
    expect(storageMock.remove).not.toHaveBeenCalled()
  })
})
