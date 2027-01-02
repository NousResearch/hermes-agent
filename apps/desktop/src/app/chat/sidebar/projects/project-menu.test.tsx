import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'

import { dismissAutoProject, restoreAutoProject } from '@/store/layout'
import { notify } from '@/store/notifications'
import { archiveProject, revealPath } from '@/store/projects'

import { ProjectMenu } from './project-menu'
import type { SidebarProjectTree } from './workspace-groups'

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

// jsdom doesn't implement ResizeObserver; Radix's PopoverContent/Arrow use it
// (via @radix-ui/react-use-size) to measure the arrow once the popover is
// actually mounted.
beforeAll(() => {
  vi.stubGlobal(
    'ResizeObserver',
    class {
      observe() {}
      unobserve() {}
      disconnect() {}
    }
  )
})

vi.mock('@/i18n', () => ({
  useI18n: () => ({
    t: {
      common: { cancel: 'Cancel', confirm: 'Confirm', done: 'Done', loading: 'Loading…' },
      sidebar: {
        projects: {
          copyPath: 'Copy path',
          deleteConfirm: 'This cannot be undone.',
          menu: 'Actions',
          menuAddFolder: 'Add folder',
          menuAppearance: 'Appearance',
          menuArchive: 'Archive',
          menuDelete: 'Delete',
          menuRename: 'Rename',
          menuSetActive: 'Set active',
          noColor: 'No color',
          hiddenFromSidebar: 'Hidden from sidebar',
          removeFromSidebar: 'Remove from sidebar',
          reveal: 'Reveal in file manager',
          undoHide: 'Undo'
        }
      }
    }
  })
}))

vi.mock('@/store/layout', () => ({
  $panesFlipped: {
    get: () => false,
    listen: () => () => {},
    subscribe: (fn: (v: boolean) => void) => {
      fn(false)

      return () => {}
    }
  },
  dismissAutoProject: vi.fn(),
  restoreAutoProject: vi.fn()
}))

vi.mock('@/store/notifications', () => ({
  notify: vi.fn()
}))

vi.mock('@/store/projects', () => ({
  archiveProject: vi.fn(),
  copyPath: vi.fn(),
  deleteProject: vi.fn(),
  openProjectAddFolder: vi.fn(),
  openProjectRename: vi.fn(),
  revealPath: vi.fn(),
  setActiveProject: vi.fn(),
  setProjectAppearance: vi.fn().mockResolvedValue(false)
}))

const project = {
  color: null,
  icon: null,
  id: 'p1',
  isAuto: false,
  label: 'Test D',
  path: '/repo'
} as unknown as SidebarProjectTree

const autoProject = {
  color: null,
  icon: null,
  id: '/auto/repo',
  isAuto: true,
  label: 'repo',
  path: '/auto/repo'
} as unknown as SidebarProjectTree

const openTriggerMenu = (trigger: HTMLElement) => {
  // Radix's dropdown trigger opens on pointerdown (a synthetic 'click' fireEvent
  // alone won't do it), so fire the full mouse sequence a real click produces —
  // same technique as session-actions-menu.test.tsx (#67500).
  fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
  fireEvent.pointerUp(trigger, { button: 0, pointerType: 'mouse' })
  fireEvent.click(trigger)
}

describe('ProjectMenu', () => {
  // When anchorRef is absent, PopoverAnchor wraps the dropdown trigger so the
  // appearance popover positions against the kebab. asChild must still reach
  // the real button (no non-forwarding wrappers inside the chain — #67500).
  it('opens the appearance popover through the kebab trigger when anchorRef is absent', async () => {
    render(<ProjectMenu isActive={false} project={project} />)

    const trigger = screen.getByRole('button', { name: 'Actions' })

    openTriggerMenu(trigger)

    const appearanceItem = await screen.findByRole('menuitem', { name: 'Appearance' })

    fireEvent.click(appearanceItem)

    // The color-swatch "No color" clear option only renders once the
    // appearance Popover is actually open — proving the click reached the
    // real button through the full Tip > PopoverAnchor > DropdownMenuTrigger
    // chain rather than getting silently dropped on an intermediate wrapper.
    expect(await screen.findByRole('button', { name: 'No color' })).toBeTruthy()
  }, 15000)

  // #73091: "Hide from sidebar" on an auto project used to be one-way — the
  // toast had no Undo and there was no restore control, so a mis-click was
  // permanent. Hiding must now offer an Undo whose click restores the id.
  it('hides an auto project with an Undo toast that restores it', async () => {
    render(<ProjectMenu isActive={false} project={autoProject} />)

    openTriggerMenu(screen.getByRole('button', { name: 'Actions' }))

    fireEvent.click(await screen.findByRole('menuitem', { name: 'Remove from sidebar' }))

    expect(dismissAutoProject).toHaveBeenCalledWith('/auto/repo')

    expect(notify).toHaveBeenCalledTimes(1)
    const input = vi.mocked(notify).mock.calls[0][0]
    expect(input.action?.label).toBe('Undo')

    // The Undo action must reach restoreAutoProject with the captured id even
    // though the row is gone — it closes over the id, not live menu state.
    expect(restoreAutoProject).not.toHaveBeenCalled()
    input.action?.onClick()
    expect(restoreAutoProject).toHaveBeenCalledWith('/auto/repo')
  }, 15000)

  // A file manager here cannot open a folder on another gateway's machine: the
  // item stays (no layout shift) but cannot reveal a same-path local folder.
  it("keeps Reveal disabled for another gateway's project", async () => {
    const studioProject = { ...autoProject, connectionId: 'studio', profile: 'research' } as SidebarProjectTree

    render(<ProjectMenu isActive={false} project={studioProject} />)
    openTriggerMenu(screen.getByRole('button', { name: 'Actions' }))

    const reveal = await screen.findByRole('menuitem', { name: 'Reveal in file manager' })

    expect(reveal.getAttribute('aria-disabled')).toBe('true')
    fireEvent.click(reveal)
    expect(revealPath).not.toHaveBeenCalled()
  }, 15000)

  // A Webapp tab names the gateway serving it `local`; its folders are there, not here.
  it("keeps Reveal disabled for a Webapp tab's own `local` project", async () => {
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'

    try {
      render(<ProjectMenu isActive={false} project={{ ...autoProject, connectionId: 'local' } as SidebarProjectTree} />)
      openTriggerMenu(screen.getByRole('button', { name: 'Actions' }))

      const reveal = await screen.findByRole('menuitem', { name: 'Reveal in file manager' })

      expect(reveal.getAttribute('aria-disabled')).toBe('true')
    } finally {
      delete window.document.documentElement.dataset.hermesDesktopHost
    }
  }, 15000)

  // #89662: the backend has had `projects.archive` for a long time, but the
  // project menu never offered it, so "set a project aside" was only reachable
  // through the CLI. An explicit project gets the Archive item.
  it('archives an explicit project from the menu', async () => {
    render(<ProjectMenu isActive={false} project={project} />)
    openTriggerMenu(screen.getByRole('button', { name: 'Actions' }))

    fireEvent.click(await screen.findByRole('menuitem', { name: 'Archive' }))

    expect(archiveProject).toHaveBeenCalledWith('p1')
  }, 15000)

  // An auto project has no row in projects.db — there is nothing to archive,
  // so the item must not be offered (it would fail the RPC).
  it('does not offer Archive for an auto project', async () => {
    render(<ProjectMenu isActive={false} project={autoProject} />)
    openTriggerMenu(screen.getByRole('button', { name: 'Actions' }))

    expect(await screen.findByRole('menuitem', { name: 'Remove from sidebar' })).toBeTruthy()
    expect(screen.queryByRole('menuitem', { name: 'Archive' })).toBeNull()
    expect(archiveProject).not.toHaveBeenCalled()
  }, 15000)
})
