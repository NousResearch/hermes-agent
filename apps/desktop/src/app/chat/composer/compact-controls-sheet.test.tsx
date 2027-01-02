import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { atom } from 'nanostores'
import { useRef } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $widthClass } from '@/app/redesign/breakpoints'
import { PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import { DropdownMenuItem } from '@/components/ui/dropdown-menu'
import { $approvalModes } from '@/store/approval-mode'
import { $repoStatusByCwd } from '@/store/coding-status'
import { $projectTree, $worktreeDialog } from '@/store/projects'
import { $currentCwd, $gatewayState, $modelPickerOpen } from '@/store/session'

import { ComposerCompactKeyboardControlsButton, useCompactControlsSheet } from './compact-controls-sheet'
import { ComposerModelRow } from './controls'
import { requestModelMenuToggle } from './focus'
import { caretOffsetInEditor, RICH_INPUT_SLOT } from './rich-editor'
import type { ChatBarState } from './types'

const setApprovalModeForOwner = vi.hoisted(() => vi.fn(async (_req: unknown, _owner: unknown, mode: string) => mode))
const setActiveProject = vi.hoisted(() => vi.fn(async () => {}))
const toggleReview = vi.hoisted(() => vi.fn())

vi.mock('@/store/approval-mode', async importOriginal => {
  const actual = await importOriginal<Record<string, unknown>>()

  return {
    ...actual,
    setApprovalModeForOwner
  }
})

vi.mock('@/store/review', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  toggleReview
}))

vi.mock('@/store/interface-mode', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  $showsAdvancedChrome: atom(true)
}))

// The Git row probes its repo 100 ms after mounting. With no bridge that probe wipes the seeded
// status and unmounts the row (and any menu opened from it) mid-test, so answer with the seed.
vi.mock('@/lib/desktop-git', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  desktopGit: () => ({ repoStatus: async () => SEEDED_REPO_STATUS, worktreeList: async () => [] })
}))

vi.mock('@/store/projects', async importOriginal => {
  const actual = await importOriginal<Record<string, unknown>>()

  return {
    ...actual,
    setActiveProject
  }
})

function sampleModel(): ChatBarState['model'] {
  return {
    canSwitch: true,
    model: 'claude-sonnet-4-6',
    modelMenuContent: <DropdownMenuItem>Switch model item</DropdownMenuItem>,
    provider: 'anthropic',
    reasoningMenuContent: <DropdownMenuItem>High effort item</DropdownMenuItem>,
    supportsFast: false,
    supportsReasoning: true,
    supportsUltrafast: false
  }
}

function Harness({
  compactControls,
  cwd,
  model,
  onChangeCwd,
  profile,
  visible = true
}: {
  compactControls: boolean
  cwd?: string
  model?: ChatBarState['model']
  onChangeCwd?: (cwd: string, sessionId?: string) => Promise<void>
  profile?: string
  visible?: boolean
}) {
  return (
    <PaneVisibleContext.Provider value={visible}>
      <HarnessBody
        compactControls={compactControls}
        cwd={cwd}
        model={model}
        onChangeCwd={onChangeCwd}
        profile={profile}
      />
    </PaneVisibleContext.Provider>
  )
}

function HarnessBody({
  compactControls,
  cwd = '/home/user/hermes-desktop',
  model = sampleModel(),
  onChangeCwd = vi.fn(async () => {}),
  profile = 'default'
}: {
  compactControls: boolean
  cwd?: string
  model?: ChatBarState['model']
  onChangeCwd?: (cwd: string, sessionId?: string) => Promise<void>
  profile?: string
}) {
  const sheet = useCompactControlsSheet(compactControls, false)
  const draftRef = useRef('unsent mobile draft')

  return (
    <div data-composer-target="main">
      <ComposerModelRow
        busy={false}
        clearDraft={vi.fn()}
        compactSheet={sheet}
        cwd={cwd}
        disabled={false}
        draftRef={draftRef}
        guidedChat={false}
        model={model}
        onChangeCwd={onChangeCwd}
        profile={profile}
        redesigned
        sessionId="sess-1"
      />
      <div contentEditable data-slot={RICH_INPUT_SLOT} role="textbox" suppressContentEditableWarning tabIndex={0}>
        unsent mobile draft
      </div>
      <ComposerCompactKeyboardControlsButton
        active={sheet.enabled}
        disabled={false}
        onOpen={sheet.openSheet}
        profile={profile}
      />
    </div>
  )
}

const SEEDED_REPO_STATUS = {
  added: 12,
  ahead: 0,
  behind: 0,
  branch: 'bb/hitbox',
  changed: 1,
  conflicted: 0,
  defaultBranch: 'main',
  detached: false,
  files: [],
  removed: 3,
  staged: 0,
  unstaged: 1,
  untracked: 0
}

function seedRepoStatus() {
  $repoStatusByCwd.set({ '/home/user/hermes-desktop': SEEDED_REPO_STATUS })
}

describe('ComposerCompactControlsSheet (HADESK-369)', () => {
  beforeEach(() => {
    setApprovalModeForOwner.mockClear()
    setActiveProject.mockClear()
    $widthClass.set('compact')
    $currentCwd.set('/home/user/hermes-desktop')
    $gatewayState.set('open')
    $approvalModes.set({ 'local::default': 'smart' })
    $projectTree.set([
      {
        id: 'proj-1',
        label: 'Hermes Desktop',
        path: '/home/user/hermes-desktop',
        repos: [],
        sessionCount: 2
      },
      {
        id: 'proj-2',
        label: 'Docs Site',
        path: '/home/user/docs-site',
        repos: [],
        sessionCount: 1
      }
    ])
  })

  afterEach(() => {
    cleanup()
    $widthClass.set('wide')
    $projectTree.set([])
    $currentCwd.set('')
    $approvalModes.set({})
    $modelPickerOpen.set(false)
    $repoStatusByCwd.set({})
    $worktreeDialog.set(null)
    toggleReview.mockClear()
  })

  it('keeps the 4 inline pills untouched when compactControls is false', () => {
    $widthClass.set('wide')
    render(<Harness compactControls={false} />)

    expect(screen.getByTestId('composer-project-pill')).toBeTruthy()
    expect(screen.getByTestId('composer-approval-pill')).toBeTruthy()
    expect(screen.getByTestId('model-pill')).toBeTruthy()
    expect(screen.getByTestId('reasoning-pill')).toBeTruthy()
    expect(screen.queryByTestId('composer-compact-controls-trigger')).toBeNull()
  })

  it('folds the 4 pills into a slim summary trigger and surfaces non-default approval mode clearly', () => {
    $approvalModes.set({ 'local::default': 'off' })
    render(<Harness compactControls />)

    expect(screen.queryByTestId('composer-project-pill')).toBeNull()
    expect(screen.queryByTestId('composer-approval-pill')).toBeNull()
    expect(screen.queryByTestId('model-pill')).toBeNull()

    const trigger = screen.getByTestId('composer-compact-controls-trigger')
    expect(trigger.hasAttribute('data-non-default-approval')).toBe(true)
    expect(screen.getByTestId('composer-compact-approval-badge').textContent).toContain('Off')
    expect(trigger.textContent).toContain('Hermes Desktop')

    // Keyboard-open 1-tap settings icon also carries a visible non-default approval dot.
    expect(screen.getByTestId('composer-approval-alert-dot')).toBeTruthy()
  })

  it('names the project in the summary once the project tree loads after the composer mounted', () => {
    const projects = $projectTree.get()
    $projectTree.set([])
    render(<Harness compactControls />)

    const trigger = screen.getByTestId('composer-compact-controls-trigger')
    expect(trigger.textContent).toContain('hermes-desktop')
    expect(trigger.textContent).not.toContain('Hermes Desktop')

    act(() => $projectTree.set(projects))
    expect(trigger.textContent).toContain('Hermes Desktop')
  })

  it('opens the bottom sheet and lets nested dropdown menus change settings without closing the sheet', async () => {
    const onChangeCwd = vi.fn(async () => {})
    $approvalModes.set({ 'local::ops': 'manual' })
    render(<Harness compactControls onChangeCwd={onChangeCwd} profile="ops" />)

    fireEvent.click(screen.getByTestId('composer-compact-controls-trigger'))
    const sheet = await screen.findByRole('dialog', { name: 'Session controls' })
    expect(sheet.getAttribute('data-slot')).toBe('composer-controls-sheet')

    // Nested Approval dropdown portals inside SheetContent and updates approval mode while keeping sheet open.
    const approvalTrigger = screen.getByTestId('composer-approval-pill')
    fireEvent.pointerDown(approvalTrigger, { button: 0, ctrlKey: false })
    fireEvent.click(await screen.findByRole('menuitemradio', { name: /Smart/i }))
    await waitFor(() =>
      expect(setApprovalModeForOwner).toHaveBeenCalledWith(
        expect.any(Function),
        { connectionId: null, profile: 'ops' },
        'smart'
      )
    )
    expect(screen.getByRole('dialog', { name: 'Session controls' })).toBeTruthy()

    // Nested Project dropdown also stays interactive inside the sheet.
    const projectTrigger = screen.getByTestId('composer-project-pill')
    fireEvent.pointerDown(projectTrigger, { button: 0, ctrlKey: false })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Docs Site' }))
    await waitFor(() => expect(onChangeCwd).toHaveBeenCalledWith('/home/user/docs-site', 'sess-1'))
    expect(screen.getByRole('dialog', { name: 'Session controls' })).toBeTruthy()
  })

  it('preserves draft text and restores editor focus on close only when opened mid-typing', async () => {
    render(<Harness compactControls />)

    const editor = screen.getByRole('textbox')
    editor.focus()
    expect(window.document.activeElement).toBe(editor)

    // Open via the keyboard-open 1-tap settings button while editor is focused.
    fireEvent.click(screen.getByTestId('composer-compact-settings-button'))
    await screen.findByRole('dialog', { name: 'Session controls' })

    // Close the sheet — focus returns to the editor and draft text is preserved.
    fireEvent.click(screen.getByRole('button', { name: 'Close' }))
    await waitFor(() => expect(screen.queryByRole('dialog', { name: 'Session controls' })).toBeNull())
    expect(window.document.activeElement).toBe(editor)
    expect(editor.textContent).toBe('unsent mobile draft')

    // Now blur the editor and open at rest — closing must not unexpectedly steal focus back into the editor.
    editor.blur()
    fireEvent.click(screen.getByTestId('composer-compact-controls-trigger'))
    await screen.findByRole('dialog', { name: 'Session controls' })
    fireEvent.click(screen.getByRole('button', { name: 'Close' }))
    await waitFor(() => expect(screen.queryByRole('dialog', { name: 'Session controls' })).toBeNull())
    expect(window.document.activeElement).not.toBe(editor)
  })

  it('puts the caret after a draft repainted while the sheet was open', async () => {
    render(<Harness compactControls />)

    const editor = screen.getByRole('textbox')
    editor.focus()
    window.getSelection()?.collapse(editor.firstChild, 3)
    fireEvent.click(screen.getByTestId('composer-compact-settings-button'))
    await screen.findByRole('dialog', { name: 'Session controls' })

    // The selection is in the sheet's own search box when the draft is replaced.
    window.getSelection()?.removeAllRanges()
    editor.replaceChildren('new draft')

    fireEvent.click(screen.getByRole('button', { name: 'Close' }))
    await waitFor(() => expect(screen.queryByRole('dialog', { name: 'Session controls' })).toBeNull())
    expect(window.document.activeElement).toBe(editor)
    expect(caretOffsetInEditor(editor)).toBe('new draft'.length)
  })

  it.each([
    ['summary trigger', 'composer-compact-controls-trigger'],
    ['keyboard-row settings button', 'composer-compact-settings-button']
  ])('restores the editor when a pointer press on the %s moved focus before the click', async (_, testId) => {
    render(<Harness compactControls />)

    const editor = screen.getByRole('textbox')
    editor.focus()

    // A mouse or touch press: pointerdown, then the browser's mousedown default moves focus onto the
    // button (native Desktop keeps that blur), then the click.
    const button = screen.getByTestId(testId)
    fireEvent.pointerDown(button, { button: 0 })
    button.focus()
    fireEvent.click(button, { detail: 1 })
    await screen.findByRole('dialog', { name: 'Session controls' })

    fireEvent.click(screen.getByRole('button', { name: 'Close' }))
    await waitFor(() => expect(screen.queryByRole('dialog', { name: 'Session controls' })).toBeNull())
    expect(window.document.activeElement).toBe(editor)
  })

  it('does not reopen the sheet by itself after the window widens and narrows again', async () => {
    render(<Harness compactControls />)

    fireEvent.click(screen.getByTestId('composer-compact-controls-trigger'))
    await screen.findByRole('dialog', { name: 'Session controls' })

    act(() => $widthClass.set('wide'))
    await waitFor(() => expect(screen.queryByRole('dialog', { name: 'Session controls' })).toBeNull())

    act(() => $widthClass.set('compact'))
    expect(screen.getByTestId('composer-compact-controls-trigger')).toBeTruthy()
    expect(screen.queryByRole('dialog', { name: 'Session controls' })).toBeNull()
  })

  it('closes the sheet when its keep-alive pane hides and does not reopen from the hidden trigger', async () => {
    const { rerender } = render(<Harness compactControls />)

    fireEvent.click(screen.getByTestId('composer-compact-controls-trigger'))
    await screen.findByRole('dialog', { name: 'Session controls' })

    rerender(<Harness compactControls visible={false} />)
    await waitFor(() => expect(screen.queryByRole('dialog', { name: 'Session controls' })).toBeNull())

    // The control is still mounted in the keep-alive pane; its open state,
    // though, is gated on visibility, so a press cannot summon the sheet over
    // the tab that actually came forward.
    fireEvent.click(screen.getByTestId('composer-compact-controls-trigger'))
    expect(screen.queryByRole('dialog', { name: 'Session controls' })).toBeNull()
  })

  it('returns focus to the control that opened the sheet when it was not opened mid-typing', async () => {
    render(<Harness compactControls />)

    const trigger = screen.getByTestId('composer-compact-controls-trigger')
    trigger.focus()
    fireEvent.click(trigger)
    await screen.findByRole('dialog', { name: 'Session controls' })

    fireEvent.click(screen.getByRole('button', { name: 'Close' }))
    await waitFor(() => expect(screen.queryByRole('dialog', { name: 'Session controls' })).toBeNull())
    expect(window.document.activeElement).toBe(trigger)
  })

  it('answers the model-menu request (hotkey, Switch provider) by opening the closed sheet, then hands it to the pill', async () => {
    render(<Harness compactControls />)

    act(() => {
      expect(requestModelMenuToggle()).toBe(true)
    })
    await screen.findByRole('dialog', { name: 'Session controls' })

    // Open, the sheet's own model pill owns the request: its menu opens and the sheet stays.
    act(() => {
      requestModelMenuToggle()
    })
    await screen.findByRole('menuitem', { name: 'Switch model item' })
    expect(screen.getByRole('dialog', { name: 'Session controls' })).toBeTruthy()
  })

  it('opens the full model picker on the request when there is no live model menu', async () => {
    render(<Harness compactControls model={{ ...sampleModel(), modelMenuContent: undefined }} />)

    act(() => {
      requestModelMenuToggle()
    })
    await waitFor(() => expect($modelPickerOpen.get()).toBe(true))
    expect(screen.queryByRole('dialog', { name: 'Session controls' })).toBeNull()
  })

  it('closes the sheet before its Git row opens the review pane', async () => {
    seedRepoStatus()
    render(<Harness compactControls />)

    fireEvent.click(screen.getByTestId('composer-compact-controls-trigger'))
    await screen.findByRole('dialog', { name: 'Session controls' })

    fireEvent.click(await screen.findByText('bb/hitbox'))
    expect(toggleReview).toHaveBeenCalledWith(null, 'main')
    await waitFor(() => expect(screen.queryByRole('dialog', { name: 'Session controls' })).toBeNull())
  })

  it('keeps the Workspace row visible inside the compact sheet on a folderless Home chat', async () => {
    $currentCwd.set('')
    const onChangeCwd = vi.fn(async () => {})
    render(<Harness compactControls cwd="" onChangeCwd={onChangeCwd} />)

    fireEvent.click(screen.getByTestId('composer-compact-controls-trigger'))
    await screen.findByRole('dialog', { name: 'Session controls' })

    const projectTrigger = screen.getByTestId('composer-project-pill')
    expect(projectTrigger.textContent).toContain('Home')

    fireEvent.pointerDown(projectTrigger, { button: 0, ctrlKey: false })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Docs Site' }))
    await waitFor(() => expect(onChangeCwd).toHaveBeenCalledWith('/home/user/docs-site', 'sess-1'))
  })

  it('closes the sheet when a Git row branch action opens the worktree dialog', async () => {
    seedRepoStatus()
    render(<Harness compactControls />)

    fireEvent.click(screen.getByTestId('composer-compact-controls-trigger'))
    const sheet = await screen.findByRole('dialog', { name: 'Session controls' })

    fireEvent.pointerDown(within(sheet).getByRole('button', { name: 'New branch' }), { button: 0, ctrlKey: false })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'New branch from bb/hitbox' }))

    expect($worktreeDialog.get()).toMatchObject({ base: 'bb/hitbox', repoPath: '/home/user/hermes-desktop' })
    await waitFor(() => expect(screen.queryByRole('dialog', { name: 'Session controls' })).toBeNull())
  })
})
