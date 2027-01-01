/**
 * The v1 -> v2 bot-metadata migration and the commit protocol that guards it.
 *
 * v1 keyed appearance by bare bot name, which collides the moment two sources
 * expose a same-named profile; v2 keys by `connectionId::profile`. Re-keying is
 * only sound on a topology where every v1 name provably means the LOCAL bot, so
 * migration refuses anything else and leaves v1 in place rather than guessing.
 *
 * The first commit is three storage operations that cannot be made atomic (clear the
 * marker, write the snapshot, set the marker), so the marker — not the snapshot
 * — is what makes v2 authoritative. That is what makes a crash mid-write
 * survivable: a markerless v2 is ignored and v1 still loads. A failed commit
 * rolls back to the last committed generation, or clears both keys when there
 * is no generation to roll back to.
 *
 * Ported from the migration half of
 * tests/remote-routing-races.test.mjs, which drove a `vm` copy of plugin.js.
 * `migratedLocalRoutes` is module-private, so where that suite asserted the
 * map's size this one asserts what the map is FOR: no route is adopted and
 * nothing is written.
 */

import { beforeEach, describe, expect, it, vi } from 'vitest'

const { hostMock } = vi.hoisted(() => ({
  hostMock: { agents: vi.fn(), profileRoutes: vi.fn() }
}))

vi.mock('@hermes/plugin-sdk', async () => {
  const { atom } = await import('nanostores')

  return { atom, host: hostMock, queryClient: undefined, useQuery: vi.fn(), useValue: vi.fn() }
})

vi.mock('./shared', () => ({ getPluginCtx: () => null, ID: 'hermes-bots' }))

type Operation = ['remove', string] | ['set', string, unknown]

interface RecordingStorage {
  get: (key: string) => Promise<unknown>
  operations: Operation[]
  remove: (key: string) => Promise<boolean | void>
  set: (key: string, value: unknown) => Promise<boolean | void>
}

/** A ctx.storage that records every operation and can be told to fail specific
 *  ones — the only way to reach the rollback and crash-window branches. */
function recordingStorage(
  initial: Record<string, unknown>,
  { failRemove = [], failSet = null, failSetTimes = Infinity, returnFalseSet = [] }: FailureSpec = {}
): RecordingStorage {
  const values = new Map(Object.entries(initial))
  const operations: Operation[] = []
  let failedSets = 0

  return {
    get: async key => values.get(key) ?? null,
    operations,
    remove: async key => {
      operations.push(['remove', key])

      if (failRemove.includes(key)) {
        throw new Error('remove failed')
      }

      values.delete(key)
    },
    set: async (key, value) => {
      operations.push(['set', key, value])

      if (returnFalseSet.includes(key)) {
        return false
      }

      if (key === failSet && failedSets < failSetTimes) {
        failedSets += 1
        throw new Error('disk full')
      }

      values.set(key, value)
    }
  }
}

interface FailureSpec {
  failRemove?: string[]
  failSet?: null | string
  failSetTimes?: number
  returnFalseSet?: string[]
}

/** A fresh module graph — the commit chain and the migrated-route map are
 *  module state, so a reload is what "the user restarts the app" means here. */
async function loadData() {
  vi.resetModules()

  return import('./data')
}

/** The one topology migration accepts: a single local source owning the bot. */
function soleLocalTopology(profile: string, targetProfile = profile) {
  hostMock.agents.mockResolvedValue({
    agents: [{ connectionId: 'local', connectionKind: 'local', profile }],
    sources: [{ connectionId: 'local', kind: 'local' }]
  })
  hostMock.profileRoutes.mockResolvedValue([{ connectionId: 'local', mode: 'local', profile, targetProfile }])
}

beforeEach(() => {
  vi.clearAllMocks()
  hostMock.agents.mockResolvedValue({ agents: [], sources: [] })
  hostMock.profileRoutes.mockResolvedValue([])
})

describe('v1 is re-keyed only where the new key is provable', () => {
  it('migrates a sole-local topology and commits the marker after the data', async () => {
    soleLocalTopology('default')

    const storage = recordingStorage({ 'bot-meta': { default: { title: 'Local' } } })
    const { $botMeta, migrateBotMeta } = await loadData()

    await expect(migrateBotMeta(storage)).resolves.toBe(true)

    expect(Object.keys($botMeta.get())).toEqual(['local::default'])
    expect(storage.operations.map(([op, key]) => `${op} ${key}`)).toEqual([
      'remove bot-meta-v2-migrated',
      'set bot-meta-v2',
      'set bot-meta-v2-migrated',
      'remove bot-meta'
    ])
  })

  it('refuses a multi-source topology rather than project v1 onto a same-named twin', async () => {
    hostMock.agents.mockResolvedValue({
      agents: [
        { connectionId: 'local', connectionKind: 'local', profile: 'default' },
        { connectionId: 'remote-a', connectionKind: 'remote', profile: 'default' }
      ],
      sources: [
        { connectionId: 'local', kind: 'local' },
        { connectionId: 'remote-a', kind: 'remote' }
      ]
    })
    hostMock.profileRoutes.mockResolvedValue([
      { connectionId: 'local', mode: 'local', profile: 'default', targetProfile: 'default' },
      { connectionId: 'remote-a', mode: 'remote', profile: 'default', targetProfile: 'remote-default' }
    ])

    const storage = recordingStorage({ 'bot-meta': { default: { title: 'Legacy local' } } })
    const { $botMeta, migrateBotMeta } = await loadData()

    await expect(migrateBotMeta(storage)).resolves.toBe(false)

    // v1 still loads, under its original bare-name key.
    expect($botMeta.get()).toEqual({ default: { title: 'Legacy local' } })
    expect(storage.operations).toEqual([])
  })

  it('refuses the whole batch when even one v1 profile has no local route', async () => {
    // All-or-nothing: adopting routes for the profiles that DO resolve would
    // half-migrate the snapshot, and the unresolved half would keep its bare
    // key forever.
    soleLocalTopology('first', 'backend-first')

    const storage = recordingStorage({
      'bot-meta': { first: { title: 'First' }, missing: { title: 'Missing' } }
    })

    const { $botMeta, migrateBotMeta } = await loadData()

    await expect(migrateBotMeta(storage)).resolves.toBe(false)

    expect($botMeta.get()).toEqual({ first: { title: 'First' }, missing: { title: 'Missing' } })
    expect(storage.operations).toEqual([])
  })
})

describe('the marker, not the snapshot, is what makes v2 authoritative', () => {
  it('hydrates a committed v2 without rewriting it', async () => {
    const v2 = { 'remote-a::default': { title: 'A' }, 'remote-b::default': { title: 'B' } }
    const storage = recordingStorage({ 'bot-meta-v2': v2, 'bot-meta-v2-migrated': true })
    const { $botMeta, migrateBotMeta } = await loadData()

    await expect(migrateBotMeta(storage)).resolves.toBe(true)

    expect($botMeta.get()).toEqual(v2)
    expect(storage.operations).toEqual([])
  })

  it('ignores a markerless v2 instead of adopting it implicitly', async () => {
    const storage = recordingStorage({ 'bot-meta-v2': { 'remote-a::default': { title: 'Uncommitted' } } })
    const { $botMeta, migrateBotMeta } = await loadData()

    await expect(migrateBotMeta(storage)).resolves.toBe(false)

    expect($botMeta.get()).toEqual({})
    expect(storage.operations).toEqual([])
  })

  it('reloads v1 when a crash left a markerless v2 behind', async () => {
    // The crash window is between the snapshot write and the marker write.
    // Whatever v2 holds there is a partial generation; v1 is the last good one.
    const storage = recordingStorage({
      'bot-meta': { first: { title: 'Rollback' } },
      'bot-meta-v2': { 'local::first': { title: 'Crash window' } }
    })

    const { $botMeta, migrateBotMeta } = await loadData()

    await expect(migrateBotMeta(storage)).resolves.toBe(false)

    expect($botMeta.get()).toEqual({ first: { title: 'Rollback' } })
  })
})

describe('a failed commit falls back to the last committed generation', () => {
  it('keeps an already committed v2 readable when quota rejects the next snapshot', async () => {
    const committed = { 'local::default': { image: 'data:image/png;base64,ONLY_COPY', title: 'Saved' } }
    const storage = recordingStorage(
      { 'bot-meta-v2': committed, 'bot-meta-v2-migrated': true },
      { returnFalseSet: ['bot-meta-v2'] }
    )
    const { commitBotMetaV2 } = await loadData()

    await expect(commitBotMetaV2(storage, { 'local::default': { title: 'Edit' } })).rejects.toThrow()

    const reloaded = await loadData()
    await expect(reloaded.migrateBotMeta(storage)).resolves.toBe(true)
    expect(reloaded.$botMeta.get()).toEqual(committed)
  })

  it('keeps the committed marker in place throughout a v2 update', async () => {
    const committed = { 'remote-a::default': { title: 'B' } }

    const storage = recordingStorage(
      { 'bot-meta-v2': committed, 'bot-meta-v2-migrated': true },
      { failSet: 'bot-meta-v2-migrated', failSetTimes: 1 }
    )

    const { commitBotMetaV2 } = await loadData()

    const next = { 'remote-a::default': { title: 'D' } }
    await commitBotMetaV2(storage, next)
    expect(storage.operations).toEqual([['set', 'bot-meta-v2', next]])

    const reloaded = await loadData()
    await expect(reloaded.migrateBotMeta(storage)).resolves.toBe(true)
    expect(reloaded.$botMeta.get()).toEqual(next)
  })

  it('clears both keys when the failed commit had no committed generation behind it', async () => {
    // First-ever migration: rolling "back" to a previous v2 is not an option,
    // so both keys must go, leaving v1 authoritative again.
    soleLocalTopology('first', 'backend-first')

    const storage = recordingStorage({ 'bot-meta': { first: { title: 'First' } } }, { failSet: 'bot-meta-v2-migrated' })

    const { $botMeta, migrateBotMeta } = await loadData()

    await expect(migrateBotMeta(storage)).resolves.toBe(false)

    expect($botMeta.get()).toEqual({ first: { title: 'First' } })
    expect(storage.operations.map(([op, key]) => `${op} ${key}`)).toEqual([
      'remove bot-meta-v2-migrated',
      'set bot-meta-v2',
      'set bot-meta-v2-migrated',
      'remove bot-meta-v2-migrated',
      'remove bot-meta-v2'
    ])

    const reloaded = await loadData()

    await expect(reloaded.migrateBotMeta(storage)).resolves.toBe(false)
    expect(reloaded.$botMeta.get()).toEqual({ first: { title: 'First' } })
  })

  it('still reloads v1 when even the rollback cleanup fails', async () => {
    // Worst case: marker write fails AND the v2 cleanup fails, so a markerless
    // v2 is left on disk. The marker rule is what saves it — v1 still wins.
    soleLocalTopology('first', 'backend-first')

    const storage = recordingStorage(
      { 'bot-meta': { first: { title: 'Rollback' } } },
      { failRemove: ['bot-meta-v2'], failSet: 'bot-meta-v2-migrated' }
    )

    const { migrateBotMeta } = await loadData()

    await expect(migrateBotMeta(storage)).resolves.toBe(false)

    const reloaded = await loadData()

    await expect(reloaded.migrateBotMeta(storage)).resolves.toBe(false)
    expect(reloaded.$botMeta.get()).toEqual({ first: { title: 'Rollback' } })
  })
})

describe('avatar data URLs and retired v1 copies are reclaimed safely (#159315)', () => {
  const png = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB'

  it('preserves unconfirmed inline photos across v1 -> v2 migration and removes v1 last', async () => {
    soleLocalTopology('default')

    const storage = recordingStorage({
      'bot-meta': { default: { image: png, imageKind: 'photo', title: 'Local' } }
    })

    const { $botMeta, migrateBotMeta } = await loadData()

    await expect(migrateBotMeta(storage)).resolves.toBe(true)

    // Unconfirmed photo stays on disk at boot so offline/never-uploaded photos survive restarts.
    expect($botMeta.get()['local::default']).toEqual({ image: png, imageKind: 'photo', title: 'Local' })
    expect(await storage.get('bot-meta')).toBeNull()
    expect(await storage.get('bot-meta-v2')).toEqual({
      'local::default': { image: png, imageKind: 'photo', title: 'Local' }
    })
    expect(storage.operations.map(([op, key]) => `${op} ${key}`)).toEqual([
      'remove bot-meta-v2-migrated',
      'set bot-meta-v2',
      'set bot-meta-v2-migrated',
      'remove bot-meta'
    ])
  })

  it('skips rewriting committed v2 on boot (preserving unconfirmed photos) and only drops lingering v1', async () => {
    const storage = recordingStorage({
      'bot-meta': { default: { image: png, title: 'Old v1' } },
      'bot-meta-v2': { 'local::default': { image: png, imageKind: 'photo', title: 'Committed' } },
      'bot-meta-v2-migrated': true
    })

    const { $botMeta, migrateBotMeta } = await loadData()

    await expect(migrateBotMeta(storage)).resolves.toBe(true)

    // Committed v2 is NOT rewritten on startup — no crash window and no loss of unconfirmed photos.
    expect(storage.operations.map(([op, key]) => `${op} ${key}`)).toEqual(['remove bot-meta'])
    expect(await storage.get('bot-meta')).toBeNull()
    expect(await storage.get('bot-meta-v2')).toEqual({
      'local::default': { image: png, imageKind: 'photo', title: 'Committed' }
    })
    expect($botMeta.get()['local::default']?.image).toBe(png)

    // Restart without contacting any server: photo is still intact.
    const reloaded = await loadData()

    await expect(reloaded.migrateBotMeta(storage)).resolves.toBe(true)
    expect(reloaded.$botMeta.get()['local::default']?.image).toBe(png)
  })

  it('keeps inline images on disk when multi-source topology stays on v1', async () => {
    hostMock.agents.mockResolvedValue({
      agents: [
        { connectionId: 'local', connectionKind: 'local', profile: 'default' },
        { connectionId: 'remote-a', connectionKind: 'remote', profile: 'default' }
      ],
      sources: [
        { connectionId: 'local', kind: 'local' },
        { connectionId: 'remote-a', kind: 'remote' }
      ]
    })

    const storage = recordingStorage({
      'bot-meta': { default: { image: png, title: 'Multi' } }
    })

    const { $botMeta, migrateBotMeta } = await loadData()

    await expect(migrateBotMeta(storage)).resolves.toBe(false)

    expect($botMeta.get().default).toEqual({ image: png, title: 'Multi' })
    expect(await storage.get('bot-meta')).toEqual({ default: { image: png, title: 'Multi' } })
    expect(storage.operations).toEqual([])
  })

  it('preserves v1 when full plugin storage returns false (without throwing) on v2 write', async () => {
    soleLocalTopology('default')

    const storage = recordingStorage(
      { 'bot-meta': { default: { color: '#22c55e', image: png, title: 'Saved Name' } } },
      { returnFalseSet: ['bot-meta-v2'] }
    )

    const { $botMeta, migrateBotMeta } = await loadData()

    await expect(migrateBotMeta(storage)).resolves.toBe(false)

    // v1 was NOT deleted: names, colors, and photos survive a restart on a full origin.
    expect(await storage.get('bot-meta')).toEqual({
      default: { color: '#22c55e', image: png, title: 'Saved Name' }
    })
    expect(await storage.get('bot-meta-v2-migrated')).toBeNull()
    expect($botMeta.get()).toEqual({ default: { color: '#22c55e', image: png, title: 'Saved Name' } })

    const reloaded = await loadData()

    await expect(reloaded.migrateBotMeta(storage)).resolves.toBe(false)
    expect(reloaded.$botMeta.get()).toEqual({ default: { color: '#22c55e', image: png, title: 'Saved Name' } })
  })

  it('preserves v1 when full plugin storage returns false on the migration marker write', async () => {
    soleLocalTopology('default')

    const storage = recordingStorage(
      { 'bot-meta': { default: { color: '#38bdf8', title: 'Marker Fail' } } },
      { returnFalseSet: ['bot-meta-v2-migrated'] }
    )

    const { migrateBotMeta } = await loadData()

    await expect(migrateBotMeta(storage)).resolves.toBe(false)
    expect(await storage.get('bot-meta')).toEqual({ default: { color: '#38bdf8', title: 'Marker Fail' } })
    expect(await storage.get('bot-meta-v2')).toBeNull()
  })

  it('does not rely on a previous local-only roster while the fleet is unavailable', async () => {
    const snapshot = { 'local::worker': { image: png } }
    const storage = recordingStorage({ 'bot-meta-v2': snapshot, 'bot-meta-v2-migrated': true })
    const data = await loadData()
    await data.migrateBotMeta(storage)
    data.observeAgentTopology({ sources: [{ connectionId: 'local', kind: 'local' }] })
    data.observeRosterTopology([{ name: 'worker' }], null, true)
    data.noteServerAvatarConfirmed('local::worker', png)
    await data.commitBotMetaV2(storage, snapshot)
    expect(await storage.get('bot-meta-v2')).toEqual(snapshot)
  })

  it('retries a failed sticky marker write when the remote machine disappears', async () => {
    const storage = recordingStorage({})
    const data = await loadData()
    vi.spyOn(storage, 'set').mockResolvedValueOnce(false)
    data.observeRosterTopology([{ name: 'worker', remoteSource: true }], null, true, storage)
    await Promise.resolve()
    data.observeAgentTopology({ sources: [{ connectionId: 'local', kind: 'local' }] }, [], storage)
    expect(await storage.get('bot-meta-multi-machine')).toBe(true)
  })

  it('drops confirmed photos only on proven single-machine installs, never when a second machine was seen or missing', async () => {
    const photoA = 'data:image/png;base64,PHOTO_A'
    const photoB = 'data:image/png;base64,PHOTO_B'

    // 1. Committed v2 already has a second machine's bot; second machine is MISSING from live roster.
    soleLocalTopology('alpha')
    const storageWithRemoteKey = recordingStorage({
      'bot-meta-v2': {
        'local::alpha': { image: photoA, title: 'Alpha' },
        'remote-b::beta': { image: photoB, title: 'Beta' }
      },
      'bot-meta-v2-migrated': true
    })

    const mod1 = await loadData()

    await expect(mod1.migrateBotMeta(storageWithRemoteKey)).resolves.toBe(true)
    mod1.observeAgentTopology(
      {
        agents: [{ connectionId: 'local', connectionKind: 'local', profile: 'alpha' }],
        sources: [{ connectionId: 'local', kind: 'local' }]
      },
      [],
      storageWithRemoteKey
    )
    mod1.noteServerAvatarConfirmed('local::alpha', photoA)
    await mod1.commitBotMetaV2(storageWithRemoteKey, mod1.$botMeta.get())

    // Both machines keep their disk copies even though remote-b was absent from the roster.
    expect(await storageWithRemoteKey.get('bot-meta-v2')).toEqual({
      'local::alpha': { image: photoA, title: 'Alpha' },
      'remote-b::beta': { image: photoB, title: 'Beta' }
    })

    // 2. Prior launch saw a second machine (sticky marker persisted); next launch only sees local.
    const storageWithStickyMulti = recordingStorage({
      'bot-meta-multi-machine': true,
      'bot-meta-v2': { 'local::alpha': { image: photoA, title: 'Alpha' } },
      'bot-meta-v2-migrated': true
    })

    const mod2 = await loadData()

    await expect(mod2.migrateBotMeta(storageWithStickyMulti)).resolves.toBe(true)
    mod2.observeAgentTopology(
      {
        agents: [{ connectionId: 'local', connectionKind: 'local', profile: 'alpha' }],
        sources: [{ connectionId: 'local', kind: 'local' }]
      },
      [],
      storageWithStickyMulti
    )
    mod2.noteServerAvatarConfirmed('local::alpha', photoA)
    await mod2.commitBotMetaV2(storageWithStickyMulti, mod2.$botMeta.get())

    expect(await storageWithStickyMulti.get('bot-meta-v2')).toEqual({
      'local::alpha': { image: photoA, title: 'Alpha' }
    })

    // 3. Desktop with host.agents still pending / failed: single-machine is NOT proven yet.
    const storageUnproven = recordingStorage({
      'bot-meta-v2': { 'local::alpha': { image: photoA, title: 'Alpha' } },
      'bot-meta-v2-migrated': true
    })

    const mod3 = await loadData()

    await expect(mod3.migrateBotMeta(storageUnproven)).resolves.toBe(true)
    mod3.noteServerAvatarConfirmed('local::alpha', photoA)
    await mod3.commitBotMetaV2(storageUnproven, mod3.$botMeta.get())

    expect(await storageUnproven.get('bot-meta-v2')).toEqual({
      'local::alpha': { image: photoA, title: 'Alpha' }
    })

    // 4. Proven single-machine install: once confirmed by profiles.get_asset, photo IS dropped from disk.
    mod3.observeAgentTopology(
      {
        agents: [{ connectionId: 'local', connectionKind: 'local', profile: 'alpha' }],
        sources: [{ connectionId: 'local', kind: 'local' }]
      },
      [],
      storageUnproven
    )
    await mod3.commitBotMetaV2(storageUnproven, mod3.$botMeta.get())

    expect(await storageUnproven.get('bot-meta-v2')).toEqual({
      'local::alpha': { title: 'Alpha' }
    })

    // 5. Launch 1 sees a second machine in roster topology (persisting sticky marker),
    //    then Launch 2 has ONLY local in both v2 and the roster: photo is still kept.
    const crossLaunchStorage = recordingStorage({
      'bot-meta-v2': { 'local::alpha': { image: photoA, title: 'Alpha' } },
      'bot-meta-v2-migrated': true
    })

    const launch1 = await loadData()

    await expect(launch1.migrateBotMeta(crossLaunchStorage)).resolves.toBe(true)
    launch1.observeRosterTopology(
      [{ connectionId: 'local', name: 'alpha' } as never],
      [
        { connectionId: 'local', kind: 'local', reachable: true },
        { connectionId: 'remote-b', kind: 'remote', reachable: false }
      ],
      false,
      crossLaunchStorage
    )
    expect(await crossLaunchStorage.get('bot-meta-multi-machine')).toBe(true)

    // Launch 2: remote-b is missing from both roster and v2 keys.
    const launch2 = await loadData()

    await expect(launch2.migrateBotMeta(crossLaunchStorage)).resolves.toBe(true)
    launch2.observeAgentTopology(
      {
        agents: [{ connectionId: 'local', connectionKind: 'local', profile: 'alpha' }],
        sources: [{ connectionId: 'local', kind: 'local' }]
      },
      [],
      crossLaunchStorage
    )
    launch2.noteServerAvatarConfirmed('local::alpha', photoA)
    await launch2.commitBotMetaV2(crossLaunchStorage, launch2.$botMeta.get())

    expect(await crossLaunchStorage.get('bot-meta-v2')).toEqual({
      'local::alpha': { image: photoA, title: 'Alpha' }
    })
  })
})
