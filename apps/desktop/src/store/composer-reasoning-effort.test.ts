// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { deferred } from '@/test/deferred'

import {
  $composerReasoningEffort,
  rescopeComposerReasoningEffort,
  setComposerReasoningEffort
} from './composer-reasoning-effort'
import { applyModelPreset } from './model-presets'
import { $activeSessionId, setComposerSelectionOwner, setConnection, setCurrentReasoningEffort } from './session'
import { dropTilesForProfile, migrateTilesForProfile } from './session-states'

beforeEach(() => {
  $activeSessionId.set(null)

  for (const connection of ['local', 'source-a', 'source-b']) {
    for (const profile of ['default', 'renamed']) {
      setComposerSelectionOwner(connection, profile)
      setComposerReasoningEffort('')
    }
  }
})

describe('composer effort ownership', () => {
  it('persists explicit picks across module reload, and follows local rename and exact removal', async () => {
    setComposerSelectionOwner('local', 'default')
    setComposerReasoningEffort('none')
    setComposerSelectionOwner('source-a', 'default')
    setComposerReasoningEffort('high')
    setComposerSelectionOwner('source-b', 'default')
    expect($composerReasoningEffort.get()).toBe('')
    await migrateTilesForProfile('default', 'renamed')
    setComposerSelectionOwner('local', 'renamed')
    expect($composerReasoningEffort.get()).toBe('none')
    setComposerSelectionOwner('source-a', 'default')
    expect($composerReasoningEffort.get()).toBe('high')
    dropTilesForProfile('default', { connectionId: 'source-b', profile: 'default' })
    expect($composerReasoningEffort.get()).toBe('high')
    dropTilesForProfile('default', { connectionId: 'source-a', profile: 'default' })
    expect($composerReasoningEffort.get()).toBe('')
    vi.resetModules()
    const reloaded = await import('./composer-reasoning-effort')
    reloaded.rescopeComposerReasoningEffort('.registry.local.renamed')
    expect(reloaded.$composerReasoningEffort.get()).toBe('none')
    // No known owner: the pick counts in this window and is saved for nobody.
    rescopeComposerReasoningEffort(null)
    setComposerReasoningEffort('low')
    expect($composerReasoningEffort.get()).toBe('low')
    setComposerSelectionOwner('local', 'renamed')
    expect($composerReasoningEffort.get()).toBe('none')
    setComposerSelectionOwner('local', 'default')
    dropTilesForProfile('renamed')
    setComposerSelectionOwner('local', 'renamed')
    expect($composerReasoningEffort.get()).toBe('')
  })

  it('keeps this window\'s pick when another window saves its own, and when its socket reconnects', async () => {
    setComposerSelectionOwner('local', 'default')
    setComposerReasoningEffort('low')
    const key = 'hermes.desktop.composer.reasoning-override.v1.registry.local.default'
    expect(localStorage.getItem(key)).toBe('low')
    vi.resetModules()
    const other = await import('./composer-reasoning-effort')
    other.setComposerReasoningEffort('max')
    expect(localStorage.getItem(key)).toBe('max')
    window.dispatchEvent(new StorageEvent('storage', { key, newValue: 'max' }))
    expect($composerReasoningEffort.get()).toBe('low')
    // The socket was opened for `renamed`; the window shows `default`.
    setComposerReasoningEffort('low')
    setConnection({ connectionId: 'local', mode: 'local', profile: 'renamed' } as never, 'default')
    expect($composerReasoningEffort.get()).toBe('low')
    setConnection(null)
  })

  it('keeps a choice saved under the new name while profile migration is pending', async () => {
    setComposerSelectionOwner('local', 'default')
    setComposerReasoningEffort('none')
    const rename = migrateTilesForProfile('default', 'renamed')
    setComposerSelectionOwner('local', 'renamed')
    setComposerReasoningEffort('high')
    await rename
    // Read back both owners from storage rather than just checking the painted atom.
    setComposerSelectionOwner('local', 'default')
    expect($composerReasoningEffort.get()).toBe('')
    setComposerSelectionOwner('local', 'renamed')
    expect($composerReasoningEffort.get()).toBe('high')
  })

  it('rolls back overlapping failed edits to confirmed intent rather than a runtime mirror', async () => {
    setComposerSelectionOwner('source-a', 'default')
    setComposerReasoningEffort('none')
    setCurrentReasoningEffort('low')
    const write = deferred<void>()
    const request = vi.fn(() => write.promise as Promise<never>)
    const ctx = { failMessage: 'failed', request, sessionId: 'runtime' }
    const first = applyModelPreset({ effort: 'high' }, ctx)
    const second = applyModelPreset({ effort: 'medium' }, ctx)
    write.reject(new Error('fixture failure'))
    await Promise.all([first, second])
    expect($composerReasoningEffort.get()).toBe('none')
    expect(request).toHaveBeenCalledTimes(2)
  })
})
