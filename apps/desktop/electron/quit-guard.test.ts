import assert from 'node:assert/strict'

import { test } from 'vitest'

import {
  type ActiveWork,
  backendOwnedByApp,
  mergeActiveWork,
  normalizeActiveWork,
  quitPromptFor,
  shouldGuardWindowClose
} from './quit-guard'

test('normalizeActiveWork drops junk and keeps the count at least the title count', () => {
  assert.deepEqual(normalizeActiveWork(null), { count: 0, titles: [] })
  assert.deepEqual(normalizeActiveWork({ count: 'many', titles: 'nope' }), { count: 0, titles: [] })
  assert.deepEqual(normalizeActiveWork({ count: -3, titles: ['  Fix login  ', '', 7] }), {
    count: 1,
    titles: ['Fix login']
  })
})

test('normalizeActiveWork keeps untitled sessions in the count', () => {
  assert.deepEqual(normalizeActiveWork({ count: 3, titles: ['Fix login'] }), { count: 3, titles: ['Fix login'] })
})

test('a chat named by its first prompt lists as one short bullet', () => {
  const prompt =
    'Summarize the release notes for the team\n\nthen draft the changelog entry for every package we touched this week'
  const work = normalizeActiveWork({ count: 1, titles: [prompt] })
  const detail = quitPromptFor(work, false, false, { backendPlace: 'local' })?.detail ?? ''
  const bullet = detail.split('\n')[0]

  assert.ok(bullet.startsWith('• Summarize the release notes for the team then draft'), bullet)
  assert.ok(bullet.endsWith('…'), bullet)
  assert.ok([...bullet].length <= 82, bullet)
  assert.doesNotMatch(detail, /more/)
})

test('mergeActiveWork de-dupes a session two windows both report', () => {
  const merged = mergeActiveWork([
    { count: 2, titles: ['Fix login', 'Ship docs'] },
    { count: 1, titles: ['Fix login'] }
  ])

  assert.deepEqual(merged, { count: 2, titles: ['Fix login', 'Ship docs'] })
})

test('quitPromptFor stays out of the way when nothing is running', () => {
  assert.equal(quitPromptFor({ count: 0, titles: [] }, false), null)
})

test('quitPromptFor stays out of the way during an update handoff', () => {
  const work = mergeActiveWork([normalizeActiveWork({ count: 2, titles: ['Fix login'] })])

  assert.ok(quitPromptFor(work, false))
  assert.equal(quitPromptFor(work, true), null)
})

test('quitPromptFor names the running chats', () => {
  const prompt = quitPromptFor({ count: 2, titles: ['Fix login', 'Ship docs'] }, false)

  assert.ok(prompt)
  assert.ok(prompt.detail.includes('• Fix login'))
  assert.ok(prompt.detail.includes('• Ship docs'))
})

test('quitPromptFor summarizes past the list cap and counts untitled work', () => {
  const prompt = quitPromptFor({ count: 9, titles: ['a', 'b', 'c', 'd', 'e', 'f'] }, false)

  assert.ok(prompt)
  assert.ok(prompt.detail.includes('• d'))
  assert.ok(!prompt.detail.includes('• e'))
  assert.ok(prompt.detail.includes('• 5 more'))
})

// #79579: only a backend the app owns (started over SSH) dies with it. The
// local profile gateway is attached (`hermes gateway ensure`), and a remote URL
// or Hermes Cloud backend is supervised elsewhere: all keep the turn running
// after the app quits, so the prompt must not claim the work is lost.
test('backendOwnedByApp: the local gateway is attached, not owned', () => {
  assert.equal(backendOwnedByApp({ ownedBackendCount: 0, primaryRouteKind: null }), false)
})

test('backendOwnedByApp: an SSH primary is owned (the app starts and stops that server)', () => {
  assert.equal(backendOwnedByApp({ ownedBackendCount: 0, primaryRouteKind: 'ssh' }), true)
})

test('backendOwnedByApp: an SSH primary attached to its host gateway is not owned, unless another SSH server is', () => {
  // The host's gateway keeps the turn running after the app quits; a private serve the app owns does not.
  assert.equal(backendOwnedByApp({ ownedBackendCount: 0, primaryRouteKind: 'ssh', primarySshAttached: true }), false)
  assert.equal(backendOwnedByApp({ ownedBackendCount: 1, primaryRouteKind: 'ssh', primarySshAttached: true }), true)
  assert.equal(quitPromptFor({ count: 1, titles: ['t'] }, false, false)?.buttons[1], 'Quit')
})

test('backendOwnedByApp: a remote URL or cloud primary with nothing spawned is not owned', () => {
  assert.equal(backendOwnedByApp({ ownedBackendCount: 0, primaryRouteKind: 'remote' }), false)
  assert.equal(backendOwnedByApp({ ownedBackendCount: 0, primaryRouteKind: 'cloud' }), false)
})

test('backendOwnedByApp: a remote primary alongside a spawned backend stays owned', () => {
  // Another window/profile may be running its turn on that local child.
  assert.equal(backendOwnedByApp({ ownedBackendCount: 1, primaryRouteKind: 'remote' }), true)
})

test('quitPromptFor warns about lost work when the app owns the backend (SSH)', () => {
  const owned = backendOwnedByApp({ ownedBackendCount: 1, primaryRouteKind: 'ssh' })
  const prompt = quitPromptFor({ count: 1, titles: ['Fix login'] }, false, owned)

  assert.ok(prompt)
  assert.ok(prompt.detail.includes('is lost'))
  assert.deepEqual(prompt.buttons, ['Keep Running', 'Quit Anyway'])
})

for (const primaryRouteKind of [null, 'remote', 'cloud'] as const) {
  test(`quitPromptFor says the agent keeps running on a ${primaryRouteKind ?? 'local gateway'} backend`, () => {
    const owned = backendOwnedByApp({ ownedBackendCount: 0, primaryRouteKind })
    const prompt = quitPromptFor({ count: 1, titles: ['Fix login'] }, false, owned)

    assert.ok(prompt)
    assert.ok(prompt.detail.includes('• Fix login'))
    assert.ok(!prompt.detail.includes('lost'), 'a backend that outlives the app loses nothing')
    assert.ok(prompt.detail.includes('keeps running'))
    assert.notDeepEqual(prompt.buttons, ['Keep Running', 'Quit Anyway'])
  })
}

// Closing the last window quits the app; the attached local gateway (cron, model
// downloads, the local model server, subagents) outlives it, terminal tabs do not.
test('quitPromptFor names what the local gateway keeps running and what stops with the app', () => {
  const prompt = quitPromptFor({ count: 1, titles: ['Fix login'] }, false, false, {
    backendPlace: 'local',
    terminalTabs: 2
  })

  assert.match(
    prompt?.detail ?? '',
    /gateway keeps running these chats and their subagents, scheduled jobs, model downloads/
  )
  assert.match(prompt?.detail ?? '', /loaded local model until it has been idle for 15 minutes/)
  assert.match(prompt?.detail ?? '', /Stops with Hermes: 2 terminal tabs/)
})

test('quitPromptFor says quitting does not cancel work on another machine, and an owned backend still warns', () => {
  const remote = quitPromptFor({ count: 1, titles: ['t'] }, false, false, { backendPlace: 'remote', terminalTabs: 0 })
  const owned = quitPromptFor({ count: 1, titles: ['t'] }, false, true, { backendPlace: 'remote', terminalTabs: 1 })

  assert.match(remote?.detail ?? '', /Quitting does not cancel them/)
  assert.doesNotMatch(remote?.detail ?? '', /model downloads|terminal tab/)
  assert.match(owned?.detail ?? '', /is lost[\s\S]*Stops with Hermes: 1 terminal tab and anything running in it\./)
})

// -- shouldGuardWindowClose -------------------------------------------------

test('shouldGuardWindowClose guards active work on the last chat window', () => {
  assert.equal(shouldGuardWindowClose({ count: 1, titles: ['Fix login'] }, false, false, false), true)
  assert.equal(shouldGuardWindowClose({ count: 3, titles: ['a', 'b', 'c'] }, false, false, false), true)
})

test('shouldGuardWindowClose does not guard when no work is active', () => {
  assert.equal(shouldGuardWindowClose({ count: 0, titles: [] }, false, false, false), false)
})

test('shouldGuardWindowClose does not guard the macOS close gesture', () => {
  // Closing the primary window there is a "stay in Dock" gesture, not a quit.
  assert.equal(shouldGuardWindowClose({ count: 2, titles: ['Fix login'] }, false, true, false), false)
})

test('shouldGuardWindowClose does not guard during a handoff', () => {
  // Update / swap / uninstall relaunch: the app is replacing itself.
  assert.equal(shouldGuardWindowClose({ count: 2, titles: ['Fix login'] }, true, false, false), false)
})

test('shouldGuardWindowClose does not guard a non-final chat window', () => {
  assert.equal(shouldGuardWindowClose({ count: 1, titles: ['Fix login'] }, false, false, true), false)
})

// -- lastActiveWorkSeen fallback semantics (via mergeActiveWork) ---------------

test('mergeActiveWork keeps a live count when the per-window map reads empty', () => {
  // A stream can reload its webContents mid-turn, dropping its map entry
  // before the guard runs; the cached summary must still count the turn.
  const mapWork = mergeActiveWork([]) // map reads empty
  const cached: ActiveWork = { count: 2, titles: ['Fix login'] }
  const merged = mergeActiveWork([mapWork, cached])
  assert.equal(merged.count, 2)
  assert.deepEqual(merged.titles, ['Fix login'])
})

test('an idle cache does not resurrect finished work', () => {
  // The cache is only refreshed by real publishes, so count=0 clears it.
  const merged = mergeActiveWork([
    { count: 0, titles: [] },
    { count: 0, titles: [] }
  ])

  assert.equal(merged.count, 0)
})
