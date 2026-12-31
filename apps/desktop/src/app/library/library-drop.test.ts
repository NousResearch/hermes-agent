/** @vitest-environment jsdom */
// Registers the real session-owner lookup.
import '@/store/session-states'

import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { ArtifactRecord } from '@/app/artifacts/artifact-utils'
import type { IndexedChat } from '@/app/artifacts/item-index-snapshot'
import type { ComposerAttachment } from '@/store/composer'
import { $connection, $selectedStoredSessionId, $sessions } from '@/store/session'

import { draftTarget, dropLibraryPicks, type LibraryPick } from './library-attach'

const PNG = 'data:image/png;base64,iVBORw0KGgo='
const api = vi.fn()

const pick = (value: string, profile: string, kind: ArtifactRecord['kind'] = 'file'): LibraryPick => {
  const from = { profile, sessionId: `source-${profile}` }
  const label = value.slice(1)

  return {
    chat: { ...from, connectionId: 'local' } as IndexedChat,
    item: { ...from, href: value, id: value, kind, label, sessionTitle: '', timestamp: 5000, value }
  }
}

function composer(chat: string) {
  const chips: ComposerAttachment[] = []
  const files: File[] = []

  return {
    chips,
    files,
    destination: {
      add: (chip: ComposerAttachment) => void chips.push(chip),
      attachFiles: (dropped: { file: File }[]) => void files.push(...dropped.map(({ file }) => file)),
      isCurrent: () => true,
      target: () => draftTarget(chat)
    }
  }
}

beforeEach(() => {
  $connection.set({ connectionId: 'local', mode: 'local', profile: 'default' } as never)
  $sessions.set([
    { id: 'main-chat', profile: 'default' },
    { id: 'split-chat', profile: 'work' }
  ] as never)
  $selectedStoredSessionId.set('main-chat')
  api.mockReset()
  api.mockImplementation(async ({ path }: { path: string }) =>
    path.startsWith('/api/fs/stat') ? { mtimeMs: 1000, stamp: 'v1' } : { dataUrl: PNG }
  )
  vi.stubGlobal('hermesDesktop', { api })
})

afterEach(() => {
  $connection.set(null)
  $sessions.set([])
  $selectedStoredSessionId.set(null)
  vi.unstubAllGlobals()
})

it("takes the split's own files, not the main chat's", async () => {
  const split = composer('split-chat')

  expect(await dropLibraryPicks([pick('/main.md', 'default')], split.destination)).toBe(false)
  expect(api).not.toHaveBeenCalled()

  expect(await dropLibraryPicks([pick('/work.md', 'work')], split.destination)).toBe(true)
  expect(split.chips).toMatchObject([
    { libraryRevision: { owner: { connectionId: 'local', profile: 'work' }, stamp: 'v1' }, refText: '@file:/work.md' }
  ])
})

it('hands a picture to the drop pipeline as bytes and keeps text and SVG as checked references', async () => {
  const split = composer('split-chat')
  const picks = [pick('/a.md', 'work'), pick('/b.png', 'work', 'image'), pick('/c.svg', 'work', 'image')]

  expect(await dropLibraryPicks(picks, split.destination)).toBe(true)
  expect(split.chips.map(chip => chip.label)).toEqual(['a.md', 'c.svg'])
  expect(split.files.map(file => [file.name, file.type, file.size])).toEqual([['b.png', 'image/png', 8]])
})

it('adds nothing when the composer moved to another draft during the checks', async () => {
  const split = composer('split-chat')
  const destination = { ...split.destination, isCurrent: () => false }

  expect(await dropLibraryPicks([pick('/a.md', 'work'), pick('/b.png', 'work', 'image')], destination)).toBe(false)
  expect([...split.chips, ...split.files]).toEqual([])
})
