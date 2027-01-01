import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import type * as Nanostores from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { deleteProfile, getProfileSoul, updateProfileSoul } from '@/hermes'
import { en } from '@/i18n/en'
import { retireLocalProfileGateways } from '@/store/gateway'
import { refreshProfiles, selectProfile, setActiveProfile } from '@/store/profile'
import { $shellChoice } from '@/store/shell-variant'
import type { ProfileInfo, UnfinishedProfileDelete } from '@/types/hermes'

import { ProfilesView } from './index'

// These tests pin the invariant this whole area exists to hold: the Manage
// Profiles page and the sidebar rail share ONE set of profile dialogs, so both
// "New Profile" entry points render the same modal (SOUL.md included), and
// deleting the profile the gateway is on re-homes to default instead of
// stranding it on a dead backend. The drift that motivated the fix got in
// precisely because nothing rendered this view.

// The classic shell's Profiles page; the redesign's Agents destination is agent-settings/directory.
beforeEach(() => $shellChoice.set(false))
afterEach(() => {
  cleanup()
  $shellChoice.set(null)
})

// Real i18n (useI18n falls back to English with no provider), so labels are the
// actual strings — no brittle key snapshot to maintain here.

// Keep editor changes and saves observable without CodeMirror's layout APIs.
vi.mock('@/components/chat/code-editor', () => ({
  CodeEditor: ({ initialValue, onChange }: { initialValue: string; onChange: (value: string) => void }) => (
    <textarea aria-label="SOUL.md" defaultValue={initialValue} onChange={event => onChange(event.target.value)} />
  )
}))

vi.mock('@/hermes', () => ({
  createProfile: vi.fn(async () => ({ name: 'x', ok: true, path: '/x' })),
  deleteProfile: vi.fn(async () => ({ ok: true, path: '/x' })),
  getProfileSoul: vi.fn(async () => ({ content: '', exists: true })),
  renameProfile: vi.fn(async () => ({ name: 'x', ok: true, path: '/x' })),
  updateProfileSoul: vi.fn(async () => ({ ok: true }))
}))

vi.mock('@/store/notifications', () => ({
  notify: vi.fn(),
  notifyError: vi.fn(),
  readableError: (error: Error) => ({ message: error.message })
}))

vi.mock('@/store/gateway', () => ({
  activeGatewayConnectionId: () => 'local',
  retireLocalProfileGateways: vi.fn()
}))

const {
  $activeGatewayProfile: activeGateway,
  $profileColors,
  $showAllProfiles,
  $unfinishedProfileDeletes
} = vi.hoisted(() => {
  const { atom } = require('nanostores') as typeof Nanostores

  return {
    $activeGatewayProfile: atom<string>('default'),
    $profileColors: atom<Record<string, string>>({}),
    $showAllProfiles: atom<boolean>(false),
    $unfinishedProfileDeletes: atom<UnfinishedProfileDelete[]>([])
  }
})

vi.mock('@/store/profile', () => ({
  $activeGatewayProfile: activeGateway,
  $profileColors,
  // `session-states` -> `preview` -> `layout` reaches this mock now that the
  // right rail is scoped per profile; layout.ts derives its grouping from it.
  $showAllProfiles,
  $unfinishedProfileDeletes,
  normalizeProfileKey: (name: null | string | undefined) => (name ?? '').trim() || 'default',
  profileLabel: (profile: { display_name?: string; name: string }) =>
    (profile.display_name ?? '').trim() || profile.name,
  refreshProfiles: vi.fn(async () => [] as ProfileInfo[]),
  selectProfile: vi.fn(),
  setActiveProfile: vi.fn()
}))

// The one non-default profile these tests act on. Its name doubles as the row's
// accessible name, so the delete helper queries by it rather than a literal.
const NAMED_PROFILE = 'work'

function makeProfile(name: string, isDefault = false): ProfileInfo {
  return {
    has_env: false,
    is_default: isDefault,
    model: null,
    name,
    path: `/home/user/.hermes/profiles/${name}`,
    provider: null,
    skill_count: 0
  }
}

// Radix's trigger opens on the pointerdown/up pair, not the synthetic click
// alone — fire the full sequence a real click produces.
function realClick(el: HTMLElement) {
  fireEvent.pointerDown(el, { button: 0, pointerType: 'mouse' })
  fireEvent.pointerUp(el, { button: 0, pointerType: 'mouse' })
  fireEvent.click(el)
}

// ProfilesView loads its list in a mount effect (refreshProfiles → setProfiles),
// so the first paint is the loader and the rows commit a microtask later. Flush
// that inside act() so the rows exist before anything queries them, and so the
// mount setState isn't left unwrapped.
async function renderProfilesView(reactStrictMode = false) {
  await act(async () => {
    render(<ProfilesView onClose={vi.fn()} />, { reactStrictMode })
  })
}

// PanelListRow labels BOTH the row's select target and its kebab with the
// profile name (`menuLabel={profile.name}`), so the name alone matches two
// buttons. Only the kebab is a menu trigger, so `expanded` disambiguates.
function findRowMenu(profileName: string) {
  return screen.findByRole('button', { expanded: false, name: profileName })
}

// Open the (only non-default) row's actions menu → Delete → confirm. The
// confirm click kicks off an async chain (deleteProfile → onDeleted refresh →
// setProfiles, plus the re-home writes), so settle it inside act() to flush
// those updates deterministically instead of leaking them past the assertions.
async function deleteTheNamedProfile() {
  realClick(await findRowMenu(NAMED_PROFILE))
  fireEvent.click(await screen.findByRole('menuitem', { name: /delete/i }))
  const confirm = await screen.findByRole('button', { name: 'Delete' })
  await act(async () => {
    fireEvent.click(confirm)
  })
}

describe('ProfilesView', () => {
  it('shows missing-file guidance only until SOUL.md is saved, not for empty files or read errors', async () => {
    vi.mocked(refreshProfiles).mockResolvedValue([makeProfile('default', true), makeProfile(NAMED_PROFILE)])
    vi.mocked(getProfileSoul).mockResolvedValueOnce({ content: '', exists: false })
    vi.mocked(updateProfileSoul).mockRejectedValueOnce(new Error('Read-only profile'))

    await renderProfilesView()

    const missing = en.profiles.soulMissing
    expect(screen.getByText(missing)).toBeTruthy()
    fireEvent.change(screen.getByLabelText('SOUL.md'), { target: { value: '# My instructions' } })
    await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Save SOUL.md' })))
    expect(screen.getByText('Read-only profile')).toBeTruthy()
    expect(screen.getByText(missing)).toBeTruthy()

    await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Save SOUL.md' })))
    expect(updateProfileSoul).toHaveBeenLastCalledWith('default', '# My instructions', undefined)
    expect(screen.queryByText(missing)).toBeNull()

    // An existing empty file is not a missing file. Selecting a row remounts
    // the editor, so the previous profile's notice must not carry over.
    const selectRow = (name: string) =>
      screen.getAllByRole('button', { name }).find(button => !button.hasAttribute('aria-haspopup'))!

    await act(async () => fireEvent.click(selectRow(NAMED_PROFILE)))
    expect(getProfileSoul).toHaveBeenLastCalledWith(NAMED_PROFILE)
    expect(screen.queryByText(missing)).toBeNull()

    vi.mocked(getProfileSoul).mockRejectedValueOnce(new Error('Could not read SOUL.md'))
    await act(async () => fireEvent.click(selectRow('default')))
    expect(screen.getByText('Could not read SOUL.md')).toBeTruthy()
    expect(screen.queryByText(missing)).toBeNull()
  })

  it('asks before another agent or closing the page drops unsaved SOUL.md text', async () => {
    vi.mocked(refreshProfiles).mockResolvedValue([makeProfile('default', true), makeProfile(NAMED_PROFILE)])
    vi.mocked(getProfileSoul).mockClear()
    const onClose = vi.fn()
    await act(async () => void render(<ProfilesView onClose={onClose} />))
    fireEvent.change(screen.getByLabelText('SOUL.md'), { target: { value: '# Mine' } })

    fireEvent.keyDown(window, { key: 'Escape' })
    fireEvent.click(await screen.findByRole('button', { name: en.common.cancel }))
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
    expect(onClose).not.toHaveBeenCalled()
    expect(screen.getByLabelText<HTMLTextAreaElement>('SOUL.md').value).toBe('# Mine')

    const rows = screen.getAllByRole('button', { name: NAMED_PROFILE })
    fireEvent.click(rows.find(button => !button.hasAttribute('aria-haspopup'))!)
    expect(getProfileSoul).not.toHaveBeenCalledWith(NAMED_PROFILE)
    fireEvent.click(await screen.findByRole('button', { name: en.previewDraft.discardConfirm }))
    await waitFor(() => expect(getProfileSoul).toHaveBeenLastCalledWith(NAMED_PROFILE))
  })

  it('keeps unsaved SOUL.md text when another agent is deleted', async () => {
    const other = makeProfile('other')
    vi.mocked(refreshProfiles).mockResolvedValue([makeProfile('default', true), other, makeProfile(NAMED_PROFILE)])
    await renderProfilesView()
    const row = screen.getAllByRole('button', { name: 'other' }).find(button => !button.hasAttribute('aria-haspopup'))!
    await act(async () => fireEvent.click(row))
    fireEvent.change(screen.getByLabelText('SOUL.md'), { target: { value: '# Mine' } })

    await deleteTheNamedProfile()
    expect(deleteProfile).toHaveBeenCalled()
    expect(screen.getByLabelText<HTMLTextAreaElement>('SOUL.md').value).toBe('# Mine')
  })

  it('names a profile whose delete did not finish, with the commands that finish or keep it', async () => {
    const message =
      "Deletion of profile 'gone' did not finish: /home/user/.hermes/profiles/gone still holds its files. " +
      'Finish it with `hermes profile delete gone`, or keep it with `hermes profile rename gone <new-name>`.'

    vi.mocked(refreshProfiles).mockResolvedValue([makeProfile('default', true)])
    $unfinishedProfileDeletes.set([{ message, name: 'gone', path: '/home/user/.hermes/profiles/gone' }])

    try {
      await renderProfilesView()

      expect(screen.getByText(`gone · ${en.profiles.unfinishedDelete}`)).toBeTruthy()
      expect(screen.getByText(message)).toBeTruthy()
      // A notice, not a row: nothing offers to select, rename or delete the tombstoned name.
      expect(screen.queryByRole('button', { name: 'gone' })).toBeNull()
    } finally {
      $unfinishedProfileDeletes.set([])
    }
  })

  it('keeps the unfinished-delete notice on an empty profile list', async () => {
    const message = "Deletion of profile 'worker' did not finish. Finish it with `hermes profile delete worker`."

    // An isolated `-p worker serve` backend lists no profiles but still reports the tombstone.
    vi.mocked(refreshProfiles).mockResolvedValue([])
    $unfinishedProfileDeletes.set([{ message, name: 'worker', path: '/home/user/.hermes/profiles/worker' }])

    try {
      await renderProfilesView()

      expect(screen.getByText(en.profiles.noProfiles)).toBeTruthy()
      expect(screen.getByText(`worker · ${en.profiles.unfinishedDelete}`)).toBeTruthy()
      expect(screen.getByText(message)).toBeTruthy()
    } finally {
      $unfinishedProfileDeletes.set([])
    }
  })

  it('never offers an empty editor that could save over a SOUL.md it failed to read', async () => {
    vi.mocked(refreshProfiles).mockResolvedValue([makeProfile('default', true)])
    vi.mocked(getProfileSoul).mockRejectedValueOnce(new Error('Could not read SOUL.md: EACCES'))
    vi.mocked(updateProfileSoul).mockClear()

    await renderProfilesView()

    expect(screen.getByText('Could not read SOUL.md: EACCES')).toBeTruthy()
    expect(screen.queryByLabelText('SOUL.md')).toBeNull()
    expect((screen.getByRole('button', { name: 'Save SOUL.md' }) as HTMLButtonElement).disabled).toBe(true)
    expect(updateProfileSoul).not.toHaveBeenCalled()

    vi.mocked(getProfileSoul).mockResolvedValueOnce({ content: '# Persona', exists: true })
    await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Retry' })))
    expect(screen.getByLabelText('SOUL.md')).toBeTruthy()
    expect(screen.queryByText('Could not read SOUL.md: EACCES')).toBeNull()
  })

  it('keeps the loaded SOUL.md when an older read of it fails late', async () => {
    vi.mocked(refreshProfiles).mockResolvedValue([makeProfile('default', true)])
    let failOlder!: (err: Error) => void
    vi.mocked(getProfileSoul)
      .mockReturnValueOnce(new Promise((_, reject) => (failOlder = reject)))
      .mockResolvedValueOnce({ content: '# Persona', exists: true })

    // StrictMode starts the read twice for the same profile.
    await renderProfilesView(true)
    await act(async () => failOlder(new Error('late failure')))

    expect(screen.getByLabelText('SOUL.md')).toBeTruthy()
    expect(screen.queryByText('late failure')).toBeNull()
  })

  it('opens the shared create dialog with the SOUL.md field (parity with the rail)', async () => {
    vi.mocked(refreshProfiles).mockResolvedValue([])

    await renderProfilesView()

    realClick(await screen.findByRole('button', { name: en.profiles.newProfile }))

    const soul = await screen.findByLabelText(/SOUL\.md/i)

    expect(soul.tagName).toBe('TEXTAREA')
  })

  it('re-homes to default when the active profile is deleted', async () => {
    const deleteProfileMock = vi.mocked(deleteProfile)
    const retireLocalProfileGatewaysMock = vi.mocked(retireLocalProfileGateways)

    deleteProfileMock.mockClear()
    retireLocalProfileGatewaysMock.mockClear()
    vi.mocked(refreshProfiles).mockResolvedValue([makeProfile('default', true), makeProfile(NAMED_PROFILE)])
    activeGateway.set(NAMED_PROFILE)

    await renderProfilesView()
    await deleteTheNamedProfile()

    await waitFor(() => expect(deleteProfile).toHaveBeenCalledWith(NAMED_PROFILE))
    expect(retireLocalProfileGateways).toHaveBeenCalledWith(NAMED_PROFILE)
    expect(retireLocalProfileGatewaysMock.mock.invocationCallOrder[0]).toBeLessThan(
      deleteProfileMock.mock.invocationCallOrder[0]
    )
    await waitFor(() => expect(selectProfile).toHaveBeenCalledWith('default'))
    expect(setActiveProfile).toHaveBeenCalledWith('default')
  })

  it('leaves the active profile alone when a different profile is deleted', async () => {
    vi.mocked(selectProfile).mockClear()
    vi.mocked(setActiveProfile).mockClear()
    vi.mocked(refreshProfiles).mockResolvedValue([makeProfile('default', true), makeProfile(NAMED_PROFILE)])
    activeGateway.set('default')

    await renderProfilesView()
    await deleteTheNamedProfile()

    await waitFor(() => expect(deleteProfile).toHaveBeenCalledWith(NAMED_PROFILE))
    // The dialog closes once the delete settles; a non-active delete must not re-home.
    await waitFor(() => expect(screen.queryByRole('button', { name: 'Delete' })).toBeNull())
    expect(selectProfile).not.toHaveBeenCalled()
    expect(setActiveProfile).not.toHaveBeenCalled()
  })
})
