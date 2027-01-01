import assert from 'node:assert/strict'

import { test } from 'vitest'

import {
  type ActiveWork,
  backendOwnedByApp,
  createActiveWorkTracker,
  mergeActiveWork,
  NO_ACTIVE_WORK,
  normalizeActiveWork,
  quitPromptFor,
  shouldGuardWindowClose
} from './quit-guard'

test('a recovering window still warns on last close without keeping the app awake', () => {
  const tracker = createActiveWorkTracker()
  tracker.report(1, { count: 1, titles: ['Deploy'] })
  tracker.rendererGone(1)
  tracker.report(2, { count: 0 })
  tracker.destroyed(2)
  assert.equal(tracker.isWorking(), false)
  assert.equal(shouldGuardWindowClose(tracker.forQuit(), false, false, false), true)
  assert.match(quitPromptFor(tracker.forQuit(), false, true)!.detail, /Deploy/)
  tracker.report(1, { count: 0 })
  assert.equal(quitPromptFor(tracker.forQuit(), false), null)
  tracker.report(1, { count: 1 })
  tracker.destroyed(1)
  assert.equal(tracker.forQuit().count, 0)
})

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
// after the app quits, so there is nothing to ask.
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
  test(`a running chat alone does not hold up a quit on a ${primaryRouteKind ?? 'local gateway'} backend, but what would be lost does`, () => {
    const owned = backendOwnedByApp({ ownedBackendCount: 0, primaryRouteKind })
    const running = { count: 1, titles: ['Fix login'] }

    assert.equal(quitPromptFor(running, false, owned), null)
    assert.equal(quitPromptFor({ ...running, unsavedPages: ['Form'] }, false, owned)?.message, 'Leave this page?')
    assert.equal(
      quitPromptFor({ ...running, unsavedFiles: ['notes.md'] }, false, owned)?.message,
      'You have unsaved changes in 1 file.'
    )
  })
}

// -- shouldGuardWindowClose -------------------------------------------------

test('shouldGuardWindowClose guards active work on the last chat window', () => {
  assert.equal(shouldGuardWindowClose({ count: 1, titles: ['Fix login'] }, false, false, false), true)
  assert.equal(shouldGuardWindowClose({ count: 3, titles: ['a', 'b', 'c'] }, false, false, false), true)
})

test('shouldGuardWindowClose leaves the app to its other windows when only an attached gateway is working', () => {
  // Asking would find nothing to ask, and then quit a popped-out Browser along with the chat window.
  const running = { count: 1, titles: ['Fix login'] }

  assert.equal(shouldGuardWindowClose(running, false, false, false, false), false)
  assert.equal(shouldGuardWindowClose({ ...running, unsavedFiles: ['notes.md'] }, false, false, false, false), true)
})

test('closing beside a Browser popout leaves file edits to the window guard, not Quit', () => {
  const dirty = { count: 0, titles: [], unsavedFiles: ['notes.md'] }

  assert.equal(shouldGuardWindowClose(dirty, false, false, false, false, true), false)
  assert.equal(shouldGuardWindowClose(dirty, false, false, false, false, false), true)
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

// -- unsaved Files-pane edits (Cowork v7.37095.0 parity) ----------------------

test('unsaved edits alone make quitting and closing the last window ask, naming the files', () => {
  const work = mergeActiveWork([
    normalizeActiveWork({ count: 0, titles: [], unsavedFiles: ['notes.md', ' '] }),
    normalizeActiveWork({ count: 0, titles: [], unsavedFiles: ['notes.md', 'plan.txt'] })
  ])

  assert.deepEqual(work.unsavedFiles, ['notes.md', 'plan.txt'])

  // The local gateway is attached, so turns alone would not ask; unsaved edits do.
  const prompt = quitPromptFor(work, false, false)

  assert.ok(prompt)
  assert.equal(prompt.message, 'You have unsaved changes in 2 files.')
  assert.ok(prompt.detail.includes('• notes.md') && prompt.detail.includes('• plan.txt'))
  assert.deepEqual(prompt.buttons, ['Cancel', 'Quit Without Saving'])
  assert.equal(quitPromptFor(work, true), null, 'an update hand-off is asked before it starts, never here')
  assert.equal(shouldGuardWindowClose(work, false, false, false), true)
})

test('unsaved Browser pages ask once for all of them, beside what else a quit would end', () => {
  const pages = { ...NO_ACTIVE_WORK, unsavedPages: ['Trip report', 'Form'] }
  const prompt = quitPromptFor(pages, false)

  assert.equal(prompt?.message, 'Leave these 2 pages?')
  assert.ok(prompt?.detail.includes('Trip report, Form'))
  assert.deepEqual(prompt?.buttons, ['Stay', 'Quit'])
  assert.equal(quitPromptFor(pages, true), null, 'an update restart is not held up')
  assert.equal(shouldGuardWindowClose(pages, false, false, false), true)

  const both = quitPromptFor({ ...pages, unsavedFiles: ['notes.md'] }, false)
  assert.equal(both?.message, 'You have unsaved changes in 1 file.')
  assert.ok(both?.detail.includes('Trip report, Form'))
})
