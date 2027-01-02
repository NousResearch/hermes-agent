// What the Library keeps names the agent that made it: renaming the agent carries it along, deleting
// the agent drops it, and another machine's agent of the same name is never touched.
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import type { ArtifactRecord } from '@/app/artifacts/artifact-utils'
import { deleteProfile, renameProfile } from '@/hermes'
import {
  $libraryKeep,
  _resetLibraryKeepForTests,
  addCollection,
  addRecent,
  itemsInView,
  keepKey,
  type LibraryView,
  loadLibraryKeep,
  removeCollection,
  restoreCollection,
  setInCollection,
  setListed,
  updateLibraryKeep
} from '@/store/library-keep'
import { setConnection } from '@/store/session'

import { DeleteProfileDialog } from './delete-profile-dialog'
import { RenameProfileDialog } from './rename-profile-dialog'

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  deleteProfile: vi.fn(async () => ({ ok: true })),
  renameProfile: vi.fn(async () => ({ name: 'writer', ok: true, path: '/x' }))
}))

const VIEWS: LibraryView[] = ['favorites', 'recent', 'hidden', 'collection:c']

const item = (profile: string, value = '/out/brief.md'): ArtifactRecord => ({
  href: value,
  id: `chat:${value}`,
  kind: 'file',
  label: 'brief.md',
  profile,
  sessionId: 'chat',
  sessionTitle: 'Moodboard',
  timestamp: 1000,
  value
})

const inline = (profile: string) => item(profile, `data:image/png;base64,${'A'.repeat(5000)}`)

/** Keep a file and an inline image of the agent in every list. */
function keepAll(owner: string, profile: string, connectionId = owner) {
  if (!$libraryKeep.get()[owner]?.collections.length) {
    updateLibraryKeep(owner, addCollection({ id: 'c', items: {}, name: 'Launch' }))
  }

  for (const entry of [item(profile), inline(profile)]) {
    updateLibraryKeep(owner, setInCollection('c', connectionId, entry, true))
    updateLibraryKeep(owner, setListed('favorites', connectionId, entry, true))
    updateLibraryKeep(owner, setListed('hidden', connectionId, entry, true))
    updateLibraryKeep(owner, addRecent(connectionId, entry))
  }
}

/** After a restart, the views that list the agent's file (with its chat's agent) and inline image. */
function listed(owner: string, profile: string, connectionId = owner): number {
  _resetLibraryKeepForTests()
  loadLibraryKeep(owner)
  const keep = $libraryKeep.get()[owner]

  return VIEWS.filter(view => {
    const shown = itemsInView({ ...keep, hidden: view === 'hidden' ? keep.hidden : {} }, view, {
      chats: {},
      items: [],
      keys: new Map()
    })

    const list = view === 'collection:c' ? keep.collections[0].items : keep[view as 'favorites' | 'hidden' | 'recent']

    return (
      shown.items.some(entry => entry.profile === profile) &&
      Object.values(shown.chats).some(chat => chat.profile === profile && chat.connectionId === connectionId) &&
      keepKey(connectionId, inline(profile)) in list
    )
  }).length
}

const stored = (owner: string) => window.localStorage.getItem(`hermes:library-keep:v1:${owner}`) ?? ''

type Owner = { connectionId: string; profile: string } | undefined

async function renameAgent(owner: Owner) {
  render(<RenameProfileDialog currentName="design" onClose={vi.fn()} open owner={owner} />)
  fireEvent.change(screen.getByLabelText(/new name/i), { target: { value: 'writer' } })
  fireEvent.click(screen.getByRole('button', { name: /^rename$/i }))
}

async function deleteAgent(owner: Owner) {
  render(
    <DeleteProfileDialog
      onClose={vi.fn()}
      open
      owner={owner}
      profile={{ name: 'design', path: '/profiles/design' } as never}
    />
  )
  fireEvent.click(screen.getByRole('button', { name: /^delete$/i }))
}

afterEach(() => {
  cleanup()
  setConnection(null)
  window.localStorage.clear()
  _resetLibraryKeepForTests()
  vi.clearAllMocks()
})

const TARGETS: Array<[string, Owner, string, string]> = [
  ['this computer', undefined, 'local', 'studio'],
  ['another machine', { connectionId: 'studio', profile: 'design' }, 'studio', 'local']
]

it.each(TARGETS)('a renamed agent on %s keeps its saved items', async (_name, owner, mine, other) => {
  keepAll(mine, 'design')
  keepAll(mine, 'research')
  // Kept in the other machine's lists, but made by the renamed agent.
  keepAll(other, 'design', mine)
  keepAll(other, 'design')

  await renameAgent(owner)
  await waitFor(() => expect(renameProfile).toHaveBeenCalled())
  await waitFor(() => expect(stored(mine)).toContain('writer'))

  expect(listed(mine, 'writer')).toBe(4)
  expect(listed(mine, 'research')).toBe(4)
  expect(stored(mine)).not.toContain('design')
  expect(listed(other, 'writer', mine)).toBe(4)
  expect(listed(other, 'design')).toBe(4)
})

it.each(TARGETS)('a deleted agent on %s leaves nothing saved', async (_name, owner, mine, other) => {
  keepAll(mine, 'design')
  keepAll(mine, 'research')
  keepAll(other, 'design')

  await deleteAgent(owner)
  await waitFor(() => expect(deleteProfile).toHaveBeenCalled())
  await waitFor(() => expect(stored(mine)).not.toContain('design'))

  expect(listed(mine, 'research')).toBe(4)
  expect(listed(other, 'design')).toBe(4)
})

it('Undo of a deleted collection follows an agent renamed or deleted meanwhile', async () => {
  keepAll('local', 'design')
  keepAll('local', 'research')
  const undoRename = restoreCollection('c', $libraryKeep.get().local)
  updateLibraryKeep('local', removeCollection('c'))

  await renameAgent(undefined)
  await waitFor(() => expect(stored('local')).toContain('writer'))
  // A new agent may take the old name; what it saves is its own.
  updateLibraryKeep('local', setListed('favorites', 'local', item('design'), true))
  updateLibraryKeep('local', undoRename)

  const names = () => Object.keys($libraryKeep.get().local.collections[0].items).map(key => key.split('\u0000')[1])
  expect(names().sort()).toEqual(['research', 'research', 'writer', 'writer'])
  expect(keepKey('local', item('design')) in $libraryKeep.get().local.favorites).toBe(true)

  const undoDelete = restoreCollection('c', $libraryKeep.get().local)
  updateLibraryKeep('local', removeCollection('c'))
  cleanup()
  render(<DeleteProfileDialog onClose={vi.fn()} open profile={{ name: 'writer', path: '/profiles/writer' } as never} />)
  fireEvent.click(screen.getByRole('button', { name: /^delete$/i }))
  await waitFor(() => expect(stored('local')).not.toContain('writer'))
  updateLibraryKeep('local', undoDelete)
  expect(names()).toEqual(['research', 'research'])
  expect(stored('local')).not.toContain('writer')
})
