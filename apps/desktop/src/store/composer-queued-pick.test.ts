// @vitest-environment jsdom
import { afterEach, describe, expect, it } from 'vitest'

import { clearPendingModelPicks, getPendingModelPicks, noteQueuedLaunchPick, trackPendingModelPick } from './composer-queued-pick'
import { getComposerSelectionScope, setComposerSelectionOwner, setConnection } from './session'
import { dropTilesForProfile, migrateTilesForProfile } from './session-states'

const key = (profile: string) => `hermes.desktop.composer.queued-pick.registry.local.${profile}`

function queueOn(profile: string) {
  setComposerSelectionOwner('local', profile)
  noteQueuedLaunchPick('s1', { model: 'm', provider: 'p' }, getComposerSelectionScope())
}

afterEach(() => {
  clearPendingModelPicks()
  setConnection(null)
  window.localStorage.clear()
})

it.each(['deferred', 'applied'])('only retires older attempts once the replacement is %s', async outcome => {
  const lifetime = new AbortController()
  const start = (model: string) => trackPendingModelPick('key', 's', { model, provider: 'p' }, 1, lifetime.signal)
  try {
    const queued = start('queued')
    queued.acknowledgeDeferred(1)
    const older = start('older')
    const replacement = start('replacement')
    const newer = start('newer')
    expect(getPendingModelPicks('key')).toEqual([newer, replacement, older, queued])
    if (outcome === 'deferred') {
      expect(replacement.acknowledgeDeferred(1)).toBe(true)
      expect(getPendingModelPicks('key')).toEqual([newer, replacement])
    } else {
      replacement.acknowledgeApplied()
      expect(getPendingModelPicks('key')).toEqual([newer])
    }
    expect(older.acknowledgeDeferred(1)).toBe(false)
    await expect(older.committed).resolves.toBeNull()
    await expect(queued.committed).resolves.toBeNull()
  } finally {
    lifetime.abort()
  }
})

describe('a queued launch pick follows its profile', () => {
  it('to its new name on rename', async () => {
    queueOn('work')
    await migrateTilesForProfile('work', 'home')
    expect([window.localStorage.getItem(key('work')), JSON.parse(window.localStorage.getItem(key('home')) ?? 'null')])
      .toEqual([null, { model: 'm', provider: 'p', sessionId: 's1' }])
  })

  it('out of storage on delete, leaving other profiles', () => {
    queueOn('work')
    queueOn('keep')
    dropTilesForProfile('work', { connectionId: 'local', profile: 'work' })
    expect([window.localStorage.getItem(key('work')), window.localStorage.getItem(key('keep'))]).toEqual([
      null,
      expect.any(String)
    ])
  })

  it('out of a direct remote\'s storage when that remote deletes it, not the same-named local one', () => {
    queueOn('work')
    setConnection({ baseUrl: 'https://box', mode: 'remote', profile: 'work' } as never)
    noteQueuedLaunchPick('s1', { model: 'm', provider: 'p' }, getComposerSelectionScope())
    const remote = `hermes.desktop.composer.queued-pick${getComposerSelectionScope()}`
    expect(window.localStorage.getItem(remote)).not.toBeNull()
    dropTilesForProfile('work')
    expect([window.localStorage.getItem(remote), window.localStorage.getItem(key('work'))]).toEqual([
      null,
      expect.any(String)
    ])
  })

  it('out of local storage for a local route, not the active remote\'s', () => {
    queueOn('work')
    setConnection({ baseUrl: 'https://box', connectionId: 'box', mode: 'remote', profile: 'work' } as never)
    noteQueuedLaunchPick('s1', { model: 'm', provider: 'p' }, getComposerSelectionScope())
    expect(getComposerSelectionScope()).toBe('.registry.box.work')
    dropTilesForProfile('work', { connectionId: '', profile: 'work' })
    expect([
      window.localStorage.getItem(key('work')),
      window.localStorage.getItem('hermes.desktop.composer.queued-pick.registry.box.work')
    ]).toEqual([null, expect.any(String)])
  })
})
