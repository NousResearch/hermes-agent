// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

import { stubStorage } from '@/test/jsdom'

import {
  $previewStatusBySession,
  clearPreviewArtifacts,
  dismissPreviewArtifact,
  recordPreviewArtifact
} from './preview-status'
import { dropTilesForProfile, migrateTilesForProfile, recordSessionEventScope } from './session-states'

afterEach(() => {
  vi.restoreAllMocks()
  $previewStatusBySession.set({})
  window.localStorage.clear()
})

it('moves local dismissals on rename and removes only the deleted owner', async () => {
  for (const [runtime, connectionId] of [
    ['rename-local', 'local'],
    ['rename-remote', 'remote']
  ]) {
    recordSessionEventScope({ session_id: runtime, connectionId, profile: 'before-rename' })
    recordPreviewArtifact(runtime, '/work/rename.html', '/work', 'rename-stored')
    dismissPreviewArtifact(runtime, '/work/rename.html', 'rename-stored')
  }

  await migrateTilesForProfile('before-rename', 'after-rename')
  recordSessionEventScope({ session_id: 'rename-new', connectionId: 'local', profile: 'after-rename' })
  recordPreviewArtifact('rename-new', '/work/rename.html', '/work', 'rename-stored')
  recordPreviewArtifact('rename-remote', '/work/rename.html', '/work', 'rename-stored')
  expect($previewStatusBySession.get()['rename-new']).toBeUndefined()
  expect($previewStatusBySession.get()['rename-remote']).toBeUndefined()
  dropTilesForProfile('after-rename')
  recordPreviewArtifact('rename-new', '/work/rename.html', '/work', 'rename-stored')
  recordPreviewArtifact('rename-remote', '/work/rename.html', '/work', 'rename-stored')
  expect($previewStatusBySession.get()['rename-new']).toHaveLength(1)
  expect($previewStatusBySession.get()['rename-remote']).toBeUndefined()
})

it('keeps a close effective in memory when storage writes fail', () => {
  recordSessionEventScope({ session_id: 'quota', connectionId: 'local', profile: 'quota' })
  recordPreviewArtifact('quota', '/work/quota.html', '/work', 'quota-stored')

  const storage = stubStorage({
    setItem: () => {
      throw new Error('quota')
    }
  })

  dismissPreviewArtifact('quota', '/work/quota.html', 'quota-stored')
  clearPreviewArtifacts('quota')
  recordPreviewArtifact('quota', '/work/quota.html', '/work', 'quota-stored')
  expect(storage.setItem).toHaveBeenCalled()
  expect($previewStatusBySession.get().quota).toBeUndefined()
})

it('honors a durable close after module reload', async () => {
  recordSessionEventScope({ session_id: 'before-reload', connectionId: 'local', profile: 'persist' })
  recordPreviewArtifact('before-reload', '/work/saved.html', '/work', 'persist-stored')
  dismissPreviewArtifact('before-reload', '/work/saved.html', 'persist-stored')
  vi.resetModules()
  const fresh = await import('./preview-status')
  const { recordSessionEventScope: scope } = await import('./session-states')
  scope({ session_id: 'after-reload', connectionId: 'local', profile: 'persist' })
  fresh.recordPreviewArtifact('after-reload', '/work/saved.html', '/work', 'persist-stored')
  expect(fresh.$previewStatusBySession.get()['after-reload']).toBeUndefined()
})
