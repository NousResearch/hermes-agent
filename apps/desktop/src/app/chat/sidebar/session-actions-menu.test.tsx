import { useStore } from '@nanostores/react'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { openSession } from '@/app/open-session'
import { ConfirmHost } from '@/components/confirm-host'
import { $narrowViewport } from '@/components/pane-shell/tree/store'
import type { SessionInfo } from '@/hermes'
import { $confirmRequest } from '@/store/confirm'
import { notify } from '@/store/notifications'
import {
  $portalAgentProjects,
  $portalProjectBackendSupport,
  $portalProjectSessions,
  mergeBackendPortalProjects,
  portalProjectCacheKey,
  recordPortalBackendProjectSupport
} from '@/store/portal-projects'
import type * as PortalProjectsSync from '@/store/portal-projects-sync'
import { moveSessionToPortalProjectSynced, restorePortalSessionMembershipSynced } from '@/store/portal-projects-sync'
import { refreshProjectTree } from '@/store/projects'
import { $selectedStoredSessionId } from '@/store/session'
import { $sessionTiles } from '@/store/session-states'
import { $shellChoice } from '@/store/shell-variant'

import { $sidebarRowSelection, EMPTY_ROW_SELECTION } from './selection'
import { RowSelectionBatchActionsContext, SessionActionsMenu, SessionContextMenu } from './session-actions-menu'

const windowState = vi.hoisted(() => ({ canOpenSessionWindow: false }))

afterEach(() => {
  cleanup()
  $confirmRequest.set(null)
  $narrowViewport.set(false)
  $shellChoice.set(null)
  $sidebarRowSelection.set(EMPTY_ROW_SELECTION)
  $portalAgentProjects.set({})
  $portalProjectBackendSupport.set({})
  $portalProjectSessions.set({})
  $selectedStoredSessionId.set(null)
  $sessionTiles.set([])
  windowState.canOpenSessionWindow = false
})

// Exercises the real SessionActionsMenu end-to-end (no DropdownMenu mock) so
// a broken asChild composition on the kebab trigger fails here — the menu
// must still open on click.

vi.mock('@/components/pane-shell/tree/store', () => {
  const listeners = new Set<(value: boolean) => void>()
  const narrowViewport = {
    value: false,
    get() {
      return this.value
    },
    set(value: boolean) {
      this.value = value
      for (const listener of listeners) {
        listener(value)
      }
    },
    listen(listener: (value: boolean) => void) {
      listeners.add(listener)

      return () => listeners.delete(listener)
    }
  }

  return {
    $narrowViewport: narrowViewport,
    closeAllTreeTabs: vi.fn(),
    closeOtherTreeTabs: vi.fn(),
    closeTreeTabsToRight: vi.fn(),
    treeTabCloseTargets: vi.fn(() => null)
  }
})
vi.mock('@/hermes', () => ({
  renameSession: vi.fn(),
  setApiRequestProfile: vi.fn(),
  setSessionUnreadRemote: vi.fn(() => Promise.resolve({ ok: true }))
}))
vi.mock('@/i18n', () => ({
  useI18n: () => ({
    t: {
      common: {
        cancel: 'Cancel',
        close: 'Close',
        confirm: 'Confirm',
        delete: 'Delete',
        done: 'Done',
        loading: 'Loading…',
        save: 'Save'
      },
      errors: { genericFailure: 'Something went wrong' },
      sidebar: {
        selectedCount: (count: number) => `${count} selected`,
        projects: {
          menuAppearance: 'Appearance',
          moveFailed: 'Could not move session',
          moveNoProjects: 'No other projects',
          movedTo: (name: string) => `Moved to ${name}`,
          moveToProject: 'Move to project',
          noColor: 'No color'
        },
        row: {
          archive: 'Archive',
          alreadyOpen: 'Already open',
          branchFrom: 'Branch from here',
          copyId: 'Copy ID',
          copyIdFailed: 'Failed to copy ID',
          deleteDesc: (title: string) => `Delete ${title}?`,
          deleteTitle: 'Delete chat?',
          deleting: 'Deleting…',
          deleted: 'Session deleted',
          newWindow: 'New window',
          openInNewTab: 'Open in new tab',
          openInNewTabAlreadyOpen: 'Open in new tab, unavailable, already open',
          export: 'Export',
          hideTabBar: 'Hide tab bar',
          markRead: 'Mark as read',
          pin: 'Pin',
          rename: 'Rename',
          renameDesc: 'Leave empty to clear.',
          renameFailed: 'Rename failed',
          renameTitle: 'Rename session',
          renamed: 'Renamed',
          sessionActions: 'Session actions',
          unarchive: 'Unarchive',
          unpin: 'Unpin',
          untitledPlaceholder: 'Untitled'
        }
      },
      zones: { closeAll: 'Close all', closeOthers: 'Close others', closeToRight: 'Close to the right' }
    }
  })
}))
vi.mock('@/app/open-session', () => ({ openSession: vi.fn() }))
vi.mock('@/lib/haptics', () => ({ triggerHaptic: vi.fn() }))
vi.mock('@/lib/profile-color', () => ({ PROFILE_SWATCHES: [] }))
vi.mock('@/lib/session-export', () => ({ exportSession: vi.fn() }))
vi.mock('@/store/gateway', () => ({ activeGateway: vi.fn(() => null) }))
vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))
vi.mock('@/store/portal-projects-sync', async importOriginal => ({
  ...(await importOriginal<typeof PortalProjectsSync>()),
  moveSessionToPortalProjectSynced: vi.fn(() => Promise.resolve(true)),
  restorePortalSessionMembershipSynced: vi.fn(() => Promise.resolve(true))
}))
vi.mock('@/store/projects', () => ({
  $projectTree: atom<unknown[]>([]),
  moveSessionToProject: vi.fn(),
  projectIdForCwd: vi.fn(() => null),
  projectRootCwd: vi.fn(() => ''),
  refreshProjectTree: vi.fn(() => Promise.resolve())
}))
vi.mock('@/store/session', () => ({
  $activeSessionId: atom<null | string>(null),
  $connection: atom<null | { mode: string }>(null),
  $cronSessions: atom<unknown[]>([]),
  $messagingSessions: atom<unknown[]>([]),
  $selectedStoredSessionId: atom<null | string>(null),
  $sessions: atom<unknown[]>([]),
  $unlistedSessionOwnerRows: atom<unknown[]>([]),
  $unreadFinishedSessionIds: atom<string[]>([]),
  getSessionOwnerHints: vi.fn(() => []),
  markSessionRead: vi.fn(),
  ownerLookupSessionRows: vi.fn(() => []),
  sessionMatchesStoredId: vi.fn(() => false),
  sessionPinId: vi.fn((s: { id: string }) => s.id),
  setSessions: vi.fn()
}))
vi.mock('@/store/session-color', () => ({
  $sessionColorOverrides: atom<Record<string, string>>({}),
  setSessionColorOverride: vi.fn()
}))
vi.mock('@/store/session-states', () => ({
  $sessionStates: atom<Record<string, unknown>>({}),
  $sessionTiles: atom<unknown[]>([]),
  closeAllOpenSessionTiles: vi.fn(),
  openSessionTile: vi.fn()
}))
vi.mock('@/store/windows', () => ({
  canOpenSessionInTerminal: () => false,
  canOpenSessionWindow: () => windowState.canOpenSessionWindow,
  isBrowserWindow: () => false,
  isHudWindow: () => false,
  isSecondaryWindow: () => false,
  openSessionInNewWindow: vi.fn(),
  openSessionInTerminal: vi.fn()
}))

function renderMenu() {
  return render(
    <SessionActionsMenu sessionId="s1" title="My session">
      <button aria-label="Session actions" type="button">
        ⋮
      </button>
    </SessionActionsMenu>
  )
}

describe('SessionActionsMenu', () => {
  it('opens the dropdown on click', async () => {
    renderMenu()

    const trigger = screen.getByRole('button', { name: 'Session actions' })

    // Radix's dropdown trigger opens on pointerdown (not on the synthetic
    // 'click' fireEvent alone would dispatch), so fire the full mouse
    // sequence a real click produces.
    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.pointerUp(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.click(trigger)

    expect(await screen.findByRole('menu')).toBeTruthy()
    expect(screen.getByRole('menuitem', { name: /rename/i })).toBeTruthy()
    expect(screen.getByRole('menuitem', { name: /archive/i })).toBeTruthy()
  })

  it('leads an unopened row menu with an enabled Open in new tab, above New window', async () => {
    windowState.canOpenSessionWindow = true
    vi.mocked(openSession).mockClear()

    renderMenu()

    const trigger = screen.getByRole('button', { name: 'Session actions' })
    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.pointerUp(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.click(trigger)

    const openInNewTab = await screen.findByRole('menuitem', { name: 'Open in new tab' })
    const items = screen.getAllByRole('menuitem')

    expect(items[0]).toBe(openInNewTab)
    expect(items[1]).toBe(screen.getByRole('menuitem', { name: 'New window' }))
    expect(openInNewTab.getAttribute('aria-disabled')).toBeNull()
    expect(within(openInNewTab).queryByText('Already open')).toBeNull()

    fireEvent.click(openInNewTab)
    expect(vi.mocked(openSession).mock.calls[0]?.slice(0, 3)).toEqual(['s1', expect.any(Function), 'tab'])
  })

  it.each([
    ['the main view', () => $selectedStoredSessionId.set('s1')],
    ['a tab tile', () => $sessionTiles.set([{ storedSessionId: 's1' }])]
  ])('keeps Open in new tab first but disabled with an Already open hint when open in %s', async (_where, markOpen) => {
    windowState.canOpenSessionWindow = true
    markOpen()
    vi.mocked(openSession).mockClear()

    const { unmount } = renderMenu()

    const trigger = screen.getByRole('button', { name: 'Session actions' })
    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.pointerUp(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.click(trigger)

    const openInNewTab = await screen.findByRole('menuitem', {
      name: 'Open in new tab, unavailable, already open'
    })

    expect(screen.getAllByRole('menuitem')[0]).toBe(openInNewTab)
    expect(openInNewTab.getAttribute('aria-disabled')).toBe('true')
    expect(within(openInNewTab).getByText('Already open')).toBeTruthy()
    // The old label is gone, so the state is only expressed by the disabled hint.
    expect(screen.queryByRole('menuitem', { name: 'Open in new tab' })).toBeNull()

    // Classic menus must grow to the content so neither the label nor the hint wraps,
    // and the hint's leading space/margin follow the writing direction (RTL-safe).
    const menu = screen.getByRole('menu')
    expect(menu.className).toContain('w-max')
    expect(menu.className).toContain('min-w-40')
    const hint = within(openInNewTab).getByText('Already open')
    expect(hint.className).toContain('ms-auto')
    expect(hint.className).toContain('shrink-0')
    expect(hint.className).toContain('ps-4')
    expect(hint.className).toContain('whitespace-nowrap')
    expect(hint.className).not.toContain('ml-auto')
    expect(within(openInNewTab).getByText('Open in new tab').className).toContain('whitespace-nowrap')

    fireEvent.click(openInNewTab)
    expect(openSession).not.toHaveBeenCalled()

    unmount()

    // The right-click menu shares the item construction, so it shows the same state.
    render(
      <SessionContextMenu sessionId="s1" title="My session">
        <button aria-label="Session row" type="button">
          Row
        </button>
      </SessionContextMenu>
    )
    fireEvent.contextMenu(screen.getByRole('button', { name: 'Session row' }))

    const contextItem = await screen.findByRole('menuitem', {
      name: 'Open in new tab, unavailable, already open'
    })
    expect(contextItem.getAttribute('aria-disabled')).toBe('true')
    expect(within(contextItem).getByText('Already open')).toBeTruthy()
  })

  it('omits Open in new tab entirely from a tab surface menu', async () => {
    windowState.canOpenSessionWindow = true

    render(
      <SessionActionsMenu sessionId="s1" surface="tab" tabPaneId="pane-1" title="My session">
        <button aria-label="Session actions" type="button">
          ⋮
        </button>
      </SessionActionsMenu>
    )

    const trigger = screen.getByRole('button', { name: 'Session actions' })
    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.pointerUp(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.click(trigger)

    await screen.findByRole('menu')
    expect(screen.queryByRole('menuitem', { name: /open in new tab/i })).toBeNull()
    expect(screen.getByRole('menuitem', { name: 'New window' })).toBeTruthy()
  })

  it('opens the rename dialog focused on its input, not the row trigger', async () => {
    renderMenu()

    const trigger = screen.getByRole('button', { name: 'Session actions' })

    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.pointerUp(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.click(trigger)

    const rename = await screen.findByRole('menuitem', { name: /rename/i })
    fireEvent.click(rename)

    // The dialog opens and its textbox takes focus. If the menu's close restored
    // focus to the row trigger instead, Space would activate the row and the
    // arrow keys would move the list rather than the caret (the reported bug).
    const dialog = await screen.findByRole('dialog')
    const input = within(dialog).getByRole('textbox')

    // eslint-disable-next-line no-restricted-globals -- asserting real focus requires the live document
    await waitFor(() => expect(document.activeElement).toBe(input))
    // eslint-disable-next-line no-restricted-globals -- asserting real focus requires the live document
    expect(document.activeElement).not.toBe(trigger)
  })

  it('names the rename field by its dialog in the redesign, and leaves classic as it was', async () => {
    const openRename = async () => {
      const trigger = screen.getByRole('button', { name: 'Session actions' })
      fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
      fireEvent.pointerUp(trigger, { button: 0, pointerType: 'mouse' })
      fireEvent.click(trigger)
      fireEvent.click(await screen.findByRole('menuitem', { name: /rename/i }))

      return within(await screen.findByRole('dialog')).getByRole('textbox')
    }

    const { unmount } = renderMenu()
    // Its placeholder ("Untitled chat") is not a name for a field holding the title.
    expect((await openRename()).getAttribute('aria-label')).toBe('Rename session')
    unmount()

    $shellChoice.set(false)
    renderMenu()
    expect((await openRename()).hasAttribute('aria-label')).toBe(false)
  })

  it('passes profile to renameSession when submitting from RenameSessionDialog', async () => {
    const { renameSession } = await import('@/hermes')
    vi.mocked(renameSession).mockResolvedValue({ ok: true, title: 'Prep Butler' })

    render(
      <SessionActionsMenu profile="personal" sessionId="s1" title="My session">
        <button aria-label="Session actions" type="button">
          ⋮
        </button>
      </SessionActionsMenu>
    )

    const trigger = screen.getByRole('button', { name: 'Session actions' })
    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.pointerUp(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.click(trigger)

    const rename = await screen.findByRole('menuitem', { name: /rename/i })
    fireEvent.click(rename)

    const dialog = await screen.findByRole('dialog')
    const input = within(dialog).getByRole('textbox')
    fireEvent.change(input, { target: { value: 'Prep Butler' } })

    const save = within(dialog).getByRole('button', { name: /save/i })
    fireEvent.click(save)

    await waitFor(() => {
      expect(renameSession).toHaveBeenCalledWith('s1', 'Prep Butler', 'personal')
    })
  })

  it('confirms before deleting — cancel keeps the session, confirm deletes it', async () => {
    const onDelete = vi.fn()
    render(
      <>
        <SessionActionsMenu onDelete={onDelete} sessionId="s1" title="My session">
          <button aria-label="Session actions" type="button">
            ⋮
          </button>
        </SessionActionsMenu>
        <ConfirmHost />
      </>
    )

    const trigger = screen.getByRole('button', { name: 'Session actions' })
    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.pointerUp(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.click(trigger)

    const deleteItem = await screen.findByRole('menuitem', { name: /delete/i })
    fireEvent.click(deleteItem)

    // The confirm dialog is up and names the session being deleted.
    expect(await screen.findByRole('dialog')).toBeTruthy()
    expect(screen.getByText(/My session/)).toBeTruthy()

    // Cancel: nothing is deleted.
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    expect(onDelete).not.toHaveBeenCalled()

    // Re-open the menu and confirm: only now does the delete call fire.
    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.pointerUp(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.click(trigger)
    const deleteItemAgain = await screen.findByRole('menuitem', { name: /delete/i })
    fireEvent.click(deleteItemAgain)

    expect(await screen.findByRole('dialog')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Delete' }))
    // ConfirmDialog shows a done beat before auto-closing (600ms); awaiting it
    // also drains the async run() update inside act().
    expect(await screen.findByText('Session deleted')).toBeTruthy()
    expect(onDelete).toHaveBeenCalledTimes(1)
  })

  it('disables the delete item when no onDelete is provided', async () => {
    render(
      <SessionActionsMenu sessionId="s1" title="My session">
        <button aria-label="Session actions" type="button">
          ⋮
        </button>
      </SessionActionsMenu>
    )

    const trigger = screen.getByRole('button', { name: 'Session actions' })
    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.pointerUp(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.click(trigger)

    const deleteItem = await screen.findByRole('menuitem', { name: /delete/i })
    expect(deleteItem.getAttribute('aria-disabled')).toBe('true')
  })

  // The sidebar's Archived view reuses this menu; its rows must offer the
  // restore verb instead of a no-op re-archive (#98813). The item still fires
  // the shared onArchive callback — the wiring dispatches it to the restore
  // path based on the row's archived state.
  it('labels the archive verb Unarchive for an already-archived row and fires the shared callback', async () => {
    const onArchive = vi.fn()
    render(
      <SessionActionsMenu archived onArchive={onArchive} sessionId="s1" title="My session">
        <button aria-label="Session actions" type="button">
          ⋮
        </button>
      </SessionActionsMenu>
    )

    const trigger = screen.getByRole('button', { name: 'Session actions' })
    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.pointerUp(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.click(trigger)

    const restoreItem = await screen.findByRole('menuitem', { name: /^unarchive$/i })
    expect(screen.queryByRole('menuitem', { name: /^archive$/i })).toBeNull()

    fireEvent.click(restoreItem)
    await waitFor(() => expect(onArchive).toHaveBeenCalledTimes(1))
  })

  it('confirms with the Enter key and cancels with Escape', async () => {
    // Classic opens a confirm on its action; the redesign opens a destructive one on Cancel (below).
    $shellChoice.set(false)
    const onDelete = vi.fn()
    render(
      <>
        <SessionActionsMenu onDelete={onDelete} sessionId="s1" title="My session">
          <button aria-label="Session actions" type="button">
            ⋮
          </button>
        </SessionActionsMenu>
        <ConfirmHost />
      </>
    )

    const trigger = screen.getByRole('button', { name: 'Session actions' })
    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.pointerUp(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.click(trigger)
    fireEvent.click(await screen.findByRole('menuitem', { name: /delete/i }))

    const dialog = await screen.findByRole('dialog')
    expect(dialog).toBeTruthy()

    // Escape cancels: dialog closes, nothing is deleted.
    fireEvent.keyDown(window.document, { key: 'Escape' })
    expect(await screen.queryByRole('dialog')).toBeNull()
    expect(onDelete).not.toHaveBeenCalled()

    // Re-open and confirm with Enter at wherever focus actually is. Firing on
    // the dialog node would pass even when the menu leaves focus on the row
    // trigger — where Enter re-activates the row instead of confirming.
    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.pointerUp(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.click(trigger)
    fireEvent.click(await screen.findByRole('menuitem', { name: /delete/i }))

    const reopened = await screen.findByRole('dialog')
    // eslint-disable-next-line no-restricted-globals -- asserting real focus requires the live document
    await waitFor(() => expect(reopened.contains(document.activeElement)).toBe(true))
    // eslint-disable-next-line no-restricted-globals -- asserting real focus requires the live document
    fireEvent.keyDown(document.activeElement!, { key: 'Enter' })

    expect(await screen.findByText('Session deleted')).toBeTruthy()
    expect(onDelete).toHaveBeenCalledTimes(1)
  })

  it('opens the redesign delete confirm on Cancel, so Enter keeps the session', async () => {
    const onDelete = vi.fn()
    render(
      <>
        <SessionActionsMenu onDelete={onDelete} sessionId="s1" title="My session">
          <button aria-label="Session actions" type="button">
            ⋮
          </button>
        </SessionActionsMenu>
        <ConfirmHost />
      </>
    )

    const trigger = screen.getByRole('button', { name: 'Session actions' })
    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.pointerUp(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.click(trigger)
    fireEvent.click(await screen.findByRole('menuitem', { name: /delete/i }))

    const cancel = await screen.findByRole('button', { name: 'Cancel' })
    // eslint-disable-next-line no-restricted-globals -- asserting real focus requires the live document
    await waitFor(() => expect(document.activeElement).toBe(cancel))
    fireEvent.keyDown(cancel, { key: 'Enter' })

    expect(onDelete).not.toHaveBeenCalled()
  })

  it('routes the same confirm guard through the context menu', async () => {
    const onDelete = vi.fn()
    render(
      <>
        <SessionContextMenu onDelete={onDelete} sessionId="s1" title="My session">
          <button aria-label="Session row" type="button">
            Row
          </button>
        </SessionContextMenu>
        <ConfirmHost />
      </>
    )

    const row = screen.getByRole('button', { name: 'Session row' })
    fireEvent.contextMenu(row)

    fireEvent.click(await screen.findByRole('menuitem', { name: /delete/i }))
    expect(await screen.findByRole('dialog')).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Delete' }))
    expect(await screen.findByText('Session deleted')).toBeTruthy()
    expect(onDelete).toHaveBeenCalledTimes(1)
  })

  // The delete question is owned by the shell-level confirm() host, not the
  // menu: the sidebar's pane unmounts when the window crosses the narrow
  // breakpoint (docked tree <-> overlay drawer). A dialog held in the menu
  // vanished mid-resize; this keeps it open, centered and answerable.
  it('keeps Delete chat? open across the narrow breakpoint, then deletes once confirmed', async () => {
    const onDelete = vi.fn()

    function SidebarSurface() {
      return (
        <SessionActionsMenu onDelete={onDelete} sessionId="s1" title="My session">
          <button aria-label="Session actions" type="button">
            ⋮
          </button>
        </SessionActionsMenu>
      )
    }

    // Mirrors the shell: the docked sidebar is unmounted while the viewport is
    // narrow, and the global host that owns the question stays mounted.
    function Harness() {
      const narrow = useStore($narrowViewport)

      return (
        <>
          {!narrow && <SidebarSurface />}
          <ConfirmHost />
        </>
      )
    }

    render(<Harness />)

    const trigger = screen.getByRole('button', { name: 'Session actions' })
    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.pointerUp(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.click(trigger)
    fireEvent.click(await screen.findByRole('menuitem', { name: /delete/i }))

    expect(await screen.findByRole('dialog')).toBeTruthy()
    expect(screen.getByText('Delete chat?')).toBeTruthy()

    // Shrink across the breakpoint: the sidebar unmounts, the dialog stays.
    act(() => $narrowViewport.set(true))
    expect(screen.getByRole('dialog')).toBeTruthy()
    expect(screen.getByText(/My session/)).toBeTruthy()

    // Expand back: the sidebar remounts, the same question is still up.
    act(() => $narrowViewport.set(false))
    expect(screen.getByRole('dialog')).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Delete' }))
    expect(await screen.findByText('Session deleted')).toBeTruthy()
    expect(onDelete).toHaveBeenCalledTimes(1)
  })

  // A canonical Bot Chat tab must not offer Rename: the write can never reach
  // the caption it names (the caption is the roster label) and the backend
  // guard refuses it anyway — the old flow toasted success over a no-op
  // (#124857). The item is omitted, not disabled, so the menu shows only
  // verbs whose result the user can observe.
  it('omits Rename (and never mounts its dialog) when renameable is false', async () => {
    const { unmount } = render(
      <SessionContextMenu onDelete={vi.fn()} renameable={false} sessionId="bot-chat" title="Bot Chat">
        <button aria-label="Session row" type="button">
          Row
        </button>
      </SessionContextMenu>
    )

    const row = screen.getByRole('button', { name: 'Session row' })
    fireEvent.contextMenu(row)

    await screen.findByRole('menu')
    expect(screen.queryByRole('menuitem', { name: /rename/i })).toBeNull()
    // The other identity verbs stay available — only Rename is gated.
    expect(screen.getByRole('menuitem', { name: /^pin$/i })).toBeTruthy()

    // No rename dialog is mounted anywhere (portals included): the verb is
    // unreachable even programmatically, not just hidden from pointer users.
    expect(screen.queryByRole('dialog')).toBeNull()
    unmount()
  })

  // $projectTree is only populated by a grouped-view visit or the flat view's
  // background warm timer (PROJECT_TREE_WARM_MS). Opening this submenu before
  // either fires must not silently show "No other projects" forever — it must
  // pull the authoritative tree itself.
  it('refreshes the project tree when the "Move to project" submenu opens in classic', async () => {
    $shellChoice.set(false)
    renderMenu()

    const trigger = screen.getByRole('button', { name: 'Session actions' })
    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.pointerUp(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.click(trigger)

    await screen.findByRole('menu')
    expect(refreshProjectTree).not.toHaveBeenCalled()

    fireEvent.click(screen.getByRole('menuitem', { name: 'Move to project' }))

    await waitFor(() => expect(refreshProjectTree).toHaveBeenCalledTimes(1))
  })

  it('shows per-agent projects and New project… in redesign Move to project submenu', async () => {
    $shellChoice.set(true)
    renderMenu()

    const trigger = screen.getByRole('button', { name: 'Session actions' })
    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.pointerUp(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.click(trigger)

    fireEvent.click(await screen.findByRole('menuitem', { name: 'Move to project' }))
    expect(await screen.findByRole('menuitem', { name: 'New project…' })).toBeTruthy()
  })
})

it('exports a remote search result using the exact owner from its row', async () => {
  const { exportSession } = await import('@/lib/session-export')
  const owner = { connectionId: 'remote-b', profile: 'research' }
  render(
    <SessionActionsMenu ownerRoute={owner} profile="research" sessionId="remote-only" title="Remote">
      <button>Actions</button>
    </SessionActionsMenu>
  )
  fireEvent.keyDown(screen.getByRole('button', { name: 'Actions' }), { key: 'Enter' })
  fireEvent.click(await screen.findByRole('menuitem', { name: 'Export' }))
  expect(exportSession).toHaveBeenCalledWith('remote-only', { profile: owner, title: 'Remote' })
})

// Both classic (one-connection list) and redesign (per-agent projects, Figma 1698:99887) offer
// "Move to project" on every agent's row.
it.each([false, true])('offers Move to project on another owner’s row (redesign=%s)', async redesign => {
  $shellChoice.set(redesign)
  render(
    <SessionActionsMenu ownerRoute={{ connectionId: 'remote-b', profile: 'research' }} sessionId="remote" title="Remote">
      <button>Actions</button>
    </SessionActionsMenu>
  )
  fireEvent.keyDown(screen.getByRole('button', { name: 'Actions' }), { key: 'Enter' })

  const move = await screen.findByRole('menuitem', { name: 'Move to project' })

  expect(move.getAttribute('aria-disabled')).toBeNull()
})

// A chat older than the `$sessions` window is listed only by its expanded project's
// `projects.project_sessions` rows; the menu must read its filing from there.
it('reads an older project chat’s filing from its hydrated project rows, so Undo restores that project', async () => {
  $shellChoice.set(true)
  const owner = { connectionId: 'remote-b', profile: 'research' }
  recordPortalBackendProjectSupport(owner, true)
  mergeBackendPortalProjects(owner, [
    { id: 'p_alpha', name: 'Alpha' },
    { id: 'p_beta', name: 'Beta' }
  ])
  const oldChat = { connection_id: 'remote-b', id: 'old-chat', profile: 'research', project_id: 'p_alpha', started_at: 1 }
  $portalProjectSessions.set({
    [portalProjectCacheKey(owner, 'p_alpha')]: {
      failed: false,
      loading: false,
      sessionCount: 1,
      sessionIds: ['old-chat'],
      sessions: [oldChat as SessionInfo]
    }
  })
  render(
    <SessionActionsMenu ownerRoute={owner} profile="research" sessionId="old-chat" title="Old chat">
      <button>Actions</button>
    </SessionActionsMenu>
  )
  fireEvent.keyDown(screen.getByRole('button', { name: 'Actions' }), { key: 'Enter' })
  fireEvent.click(await screen.findByRole('menuitem', { name: 'Move to project' }))

  expect(await screen.findByRole('menuitem', { name: 'Remove from project' })).toBeTruthy()
  fireEvent.click(screen.getByRole('menuitem', { name: 'Beta' }))
  await waitFor(() => expect(notify).toHaveBeenCalled())
  const toast = vi.mocked(notify).mock.calls.at(-1)?.[0] as { action: { onClick: () => void } }
  toast.action.onClick()

  expect(restorePortalSessionMembershipSynced).toHaveBeenCalledWith(
    owner,
    'old-chat',
    expect.objectContaining({ backendSupported: true, storedProjectId: 'p_alpha' })
  )
})

it('passes git_repo_root to the Portal project submenu so deeper repo-owned worktrees are active and movable to the cwd project', async () => {
  $shellChoice.set(true)
  const owner = { connectionId: 'remote-b', profile: 'research' }
  recordPortalBackendProjectSupport(owner, true)
  mergeBackendPortalProjects(owner, [
    { id: 'p_wt', name: 'Worktree Folder', primary_path: '/wt' },
    { id: 'p_repo', name: 'Canonical Repo', primary_path: '/repos/app' }
  ])
  const wtChat = {
    connection_id: 'remote-b',
    cwd: '/wt/chat',
    git_repo_root: '/repos/app',
    id: 'wt-chat',
    profile: 'research',
    project_id: null,
    started_at: 1
  }
  $portalProjectSessions.set({
    [portalProjectCacheKey(owner, 'p_repo')]: {
      failed: false,
      loading: false,
      sessionCount: 1,
      sessionIds: ['wt-chat'],
      sessions: [wtChat as SessionInfo]
    }
  })
  render(
    <SessionActionsMenu ownerRoute={owner} profile="research" sessionId="wt-chat" title="WT chat">
      <button>Actions</button>
    </SessionActionsMenu>
  )
  fireEvent.keyDown(screen.getByRole('button', { name: 'Actions' }), { key: 'Enter' })
  fireEvent.click(await screen.findByRole('menuitem', { name: 'Move to project' }))

  const repoItem = await screen.findByRole('menuitem', { name: 'Canonical Repo' })
  vi.mocked(moveSessionToPortalProjectSynced).mockClear()
  vi.mocked(notify).mockClear()
  fireEvent.click(repoItem)
  expect(moveSessionToPortalProjectSynced).not.toHaveBeenCalled()

  fireEvent.keyDown(screen.getByRole('button', { name: 'Actions' }), { key: 'Enter' })
  fireEvent.click(await screen.findByRole('menuitem', { name: 'Move to project' }))
  const wtItem = await screen.findByRole('menuitem', { name: 'Worktree Folder' })
  fireEvent.click(wtItem)
  await waitFor(() => expect(notify).toHaveBeenCalled())
  expect(moveSessionToPortalProjectSynced).toHaveBeenCalledWith(
    owner,
    'wt-chat',
    expect.objectContaining({ id: 'p_wt' })
  )
  const toast = vi.mocked(notify).mock.calls.at(-1)?.[0] as { action: { onClick: () => void }; message: string }
  expect(toast.message).toBe('Moved to Worktree Folder.')
  toast.action.onClick()
  expect(restorePortalSessionMembershipSynced).toHaveBeenCalledWith(
    owner,
    'wt-chat',
    expect.objectContaining({
      backendSupported: true,
      fallbackProject: expect.objectContaining({ id: 'p_repo' })
    })
  )
})

// A ⇧/⌘ multi-selection escalates the row menu's Archive and Delete into batch
// verbs: the label carries the count, the dispatch acts on EVERY selected row
// through the container-provided RowSelectionBatchActions (context), and the
// single-row callback is never called. A row outside the selection keeps the
// plain per-row behavior (no count, `onArchive`/`onDelete` directly).
describe('batch verbs during a multi-selection', () => {
  it('archives the whole selection when the right-clicked row is part of it', async () => {
    const onArchive = vi.fn()
    const archiveRows = vi.fn()
    $sidebarRowSelection.set({ anchor: 'p::a', selected: new Set(['p::a', 'p::b']) })

    render(
      <RowSelectionBatchActionsContext.Provider value={{ archiveRows, deleteRows: vi.fn() }}>
        <SessionContextMenu onArchive={onArchive} rowKey="p::a" sessionId="s1" title="My session">
          <button aria-label="Session row" type="button">
            Row
          </button>
        </SessionContextMenu>
      </RowSelectionBatchActionsContext.Provider>
    )

    fireEvent.contextMenu(screen.getByRole('button', { name: 'Session row' }))
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Archive (2)' }))

    expect(archiveRows).toHaveBeenCalledTimes(1)
    expect([...(archiveRows.mock.calls[0]![0] as Set<string>)]).toEqual(['p::a', 'p::b'])
    expect(onArchive).not.toHaveBeenCalled()
  })

  it('confirms batch Delete against the count and dispatches deleteRows', async () => {
    const onDelete = vi.fn()
    const deleteRows = vi.fn()
    $sidebarRowSelection.set({ anchor: 'p::a', selected: new Set(['p::a', 'p::b', 'p::c']) })

    render(
      <RowSelectionBatchActionsContext.Provider value={{ archiveRows: vi.fn(), deleteRows }}>
        <SessionContextMenu onDelete={onDelete} rowKey="p::a" sessionId="s1" title="My session">
          <button aria-label="Session row" type="button">
            Row
          </button>
        </SessionContextMenu>
      </RowSelectionBatchActionsContext.Provider>
    )

    fireEvent.contextMenu(screen.getByRole('button', { name: 'Session row' }))
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Delete (3)' }))

    // The shell-level confirm request names the count, not the right-clicked title.
    await waitFor(() => expect($confirmRequest.get()).toBeTruthy())
    const pending = $confirmRequest.get()!

    expect(String(pending.description)).toContain('3 selected')

    await pending.onConfirm?.()
    expect(deleteRows).toHaveBeenCalledTimes(1)
    expect((deleteRows.mock.calls[0]![0] as Set<string>).size).toBe(3)
    expect(onDelete).not.toHaveBeenCalled()
    $confirmRequest.set(null)
  })

  it('stays per-row for a row outside the selection', async () => {
    const onArchive = vi.fn()
    const archiveRows = vi.fn()
    $sidebarRowSelection.set({ anchor: 'p::x', selected: new Set(['p::x', 'p::y']) })

    render(
      <RowSelectionBatchActionsContext.Provider value={{ archiveRows, deleteRows: vi.fn() }}>
        <SessionContextMenu onArchive={onArchive} rowKey="p::a" sessionId="s1" title="My session">
          <button aria-label="Session row" type="button">
            Row
          </button>
        </SessionContextMenu>
      </RowSelectionBatchActionsContext.Provider>
    )

    fireEvent.contextMenu(screen.getByRole('button', { name: 'Session row' }))
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Archive' }))

    expect(onArchive).toHaveBeenCalledTimes(1)
    expect(archiveRows).not.toHaveBeenCalled()
  })
})
