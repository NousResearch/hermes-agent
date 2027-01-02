import './compact-controls-sheet.css'

import { DEFAULT_REASONING_EFFORT } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import { type MouseEvent, type MutableRefObject, useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { $widthClass } from '@/app/redesign/breakpoints'
import { isElementInHiddenPane } from '@/components/pane-shell/pane-visibility'
import { Button } from '@/components/ui/button'
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from '@/components/ui/sheet'
import { useI18n } from '@/i18n'
import { pathLeaf } from '@/lib/display-path'
import { hostHas } from '@/lib/host-capabilities'
import { Shield, ShieldOff, SlidersHorizontal } from '@/lib/icons'
import { formatModelPillLabel } from '@/lib/model-status-label'
import { reasoningEffortLabel } from '@/lib/reasoning-effort'
import { useStoreSelector } from '@/lib/use-session-slice'
import { cn } from '@/lib/utils'
import type { ApprovalMode } from '@/store/approval-mode'
import { repoStatusForCwd } from '@/store/coding-status'
import { $projectTree, $worktreeDialog, projectNameForCwd } from '@/store/projects'
import { $currentCwd, $currentModelSource, $defaultReasoningEffort, setModelPickerOpen } from '@/store/session'
import { $signUpRequired } from '@/store/visitor-access'

import { useComposerCodingRow } from './coding-status'
import { useComposerModelPillLabel } from './contrib'
import { GHOST_ICON_BTN } from './control-classes'
import { focusEditorWithCaret, onComposerModelMenuRequest } from './focus'
import { ModelPill } from './model-pill'
import { ReasoningPill } from './reasoning-pill'
import { RICH_INPUT_SLOT } from './rich-editor'
import { useComposerScope } from './scope'
import { CodingStatusRow } from './status-stack/coding-row'
import type { ChatBarState } from './types'
import { useComposerVisible } from './visibility'
import { ComposerApprovalPill, ComposerProjectPill, useComposerApprovalMode } from './workspace-controls'

const UNKNOWN_TIER = atom('')

interface CompactControlsSummary {
  approvalLabel: string
  /** null while unread (never read, or its gateway went away): labelled Unknown, never Smart. */
  approvalMode: ApprovalMode | null
  effortLabel: string | null
  modelLabel: string
  nonDefaultApproval: boolean
  pinnedOverride: boolean
  projectLabel: string | null
}

function captureActiveEditorSelection(): (() => void) | null {
  const editor = document.activeElement

  if (!(editor instanceof HTMLElement) || editor.dataset.slot !== RICH_INPUT_SLOT) {
    return null
  }

  const selection = window.getSelection()

  const savedRange =
    selection?.anchorNode &&
    selection.focusNode &&
    editor.contains(selection.anchorNode) &&
    editor.contains(selection.focusNode)
      ? {
          anchorNode: selection.anchorNode,
          anchorOffset: selection.anchorOffset,
          focusNode: selection.focusNode,
          focusOffset: selection.focusOffset
        }
      : null

  return () => {
    if (!editor.isConnected || isElementInHiddenPane(editor)) {
      return
    }

    // A draft repainted behind the sheet replaced the saved nodes: then the caret goes to its end.
    focusEditorWithCaret(editor)

    if (savedRange && editor.contains(savedRange.anchorNode) && editor.contains(savedRange.focusNode)) {
      window
        .getSelection()
        ?.setBaseAndExtent(
          savedRange.anchorNode,
          savedRange.anchorOffset,
          savedRange.focusNode,
          savedRange.focusOffset
        )
    }
  }
}

/** What closing the sheet hands focus back to: the editor and its caret when the sheet opened
 *  mid-typing, otherwise the control that opened it. The triggers are not Radix SheetTriggers, so
 *  Radix has no trigger of its own to return focus to and would leave it on the document. */
function captureFocusRestore(): (() => void) | null {
  const restoreEditor = captureActiveEditorSelection()

  if (restoreEditor) {
    return restoreEditor
  }

  const opener = document.activeElement

  if (!(opener instanceof HTMLElement) || opener === document.body) {
    return null
  }

  return () => {
    if (opener.isConnected && !isElementInHiddenPane(opener)) {
      opener.focus({ preventScroll: true })
    }
  }
}

type FocusRestore = () => void

/** A mouse or touch press moves focus onto the pressed button before its click runs (native Desktop
 *  keeps that blur), so the editor and caret the user was typing in are captured on pointerdown and
 *  handed to the click. A keyboard activation (click detail 0) has no press: the open captures focus. */
function usePressCapturedOpen(onOpen: (pressRestore?: FocusRestore | null) => void) {
  const pressRestore = useRef<FocusRestore | null>(null)

  return {
    onClick: (event: MouseEvent) => {
      const restore = event.detail > 0 ? pressRestore.current : null
      pressRestore.current = null
      onOpen(restore)
    },
    onPointerDown: () => {
      pressRestore.current = captureActiveEditorSelection()
    }
  }
}

export interface CompactControlsSheetState {
  enabled: boolean
  handleCloseAutoFocus: (event: Event) => void
  open: boolean
  openSheet: (pressRestore?: FocusRestore | null) => void
  setOpen: (open: boolean) => void
}

/** Coordinates the compact controls bottom sheet's open state, responsive gate, and where focus
 *  goes on close (the editor's caret when opened mid-typing, else the opener). */
export function useCompactControlsSheet(redesigned = true, hudMode = false): CompactControlsSheetState {
  const paneVisible = useComposerVisible()
  const compactWidth = useStore($widthClass) === 'compact'
  const signUpRequired = useStore($signUpRequired)
  const [open, setOpenState] = useState(false)
  const restoreFocusRef = useRef<(() => void) | null>(null)
  const visibleRef = useRef(paneVisible)
  visibleRef.current = paneVisible
  const enabled = redesigned && !hudMode && compactWidth && !signUpRequired

  // Leaving compact (a wider window, the sign-up wall) unmounts the sheet. Drop its open state too,
  // or coming back to compact would reopen it with no user action.
  if (!enabled && open) {
    setOpenState(false)
  }

  // A keep-alive tab switch or floating-composer swap hides this composer. The
  // dialog must not outlive it over the newly fronted tab, must not latch open
  // while hidden, and its close must not hand focus back into the hidden pane.
  useLayoutEffect(() => {
    if (!paneVisible) {
      setOpenState(false)
    }
  }, [paneVisible])

  const setOpen = useCallback((next: boolean) => {
    setOpenState(visibleRef.current ? next : false)
  }, [])

  const openSheet = useCallback((pressRestore?: FocusRestore | null) => {
    if (!visibleRef.current) {
      return
    }

    restoreFocusRef.current = pressRestore ?? captureFocusRestore()
    setOpenState(true)
  }, [])

  const handleCloseAutoFocus = useCallback((event: Event) => {
    const restore = restoreFocusRef.current
    restoreFocusRef.current = null

    if (!visibleRef.current) {
      event.preventDefault()

      return
    }

    if (restore) {
      event.preventDefault()
      restore()
    }
  }, [])

  return {
    enabled,
    handleCloseAutoFocus,
    open: enabled && open && paneVisible,
    openSheet,
    setOpen
  }
}

function resolveModelSummaryLabel({
  customPillLabel,
  currentModel,
  fastMode,
  fallbackLabel,
  model,
  runtimeId,
  serviceTier
}: {
  customPillLabel: null | string | undefined
  currentModel: string
  fastMode: boolean
  fallbackLabel: string
  model: ChatBarState['model']
  runtimeId: null | string
  serviceTier: string
}): string {
  if (!currentModel.trim()) {
    return fallbackLabel
  }

  if (customPillLabel) {
    return customPillLabel
  }

  return formatModelPillLabel(currentModel, {
    fastMode,
    listed: model.listedModels,
    requireCapabilities: !runtimeId,
    serviceTier,
    supportsFast: model.supportsFast,
    supportsUltrafast: model.supportsUltrafast
  })
}

function resolveEffortSummaryLabel({
  defaultEffort,
  model,
  reasoningEffort,
  reasoningEffortWire,
  reasoningPending
}: {
  defaultEffort: string
  model: ChatBarState['model']
  reasoningEffort: string
  reasoningEffortWire: string
  reasoningPending: boolean
}): string | null {
  if (!model.reasoningMenuContent || model.supportsReasoning === false || reasoningPending) {
    return null
  }

  return reasoningEffortLabel(
    reasoningEffort || model.configuredEffort || defaultEffort || DEFAULT_REASONING_EFFORT,
    reasoningEffortWire
  )
}

function useCompactControlsSummary({
  cwd,
  model,
  profile
}: {
  cwd?: null | string
  model: ChatBarState['model']
  profile?: null | string
}): CompactControlsSummary {
  const { t } = useI18n()
  const view = useSessionView()
  const viewModel = useStore(view.$model)
  const fastMode = useStore(view.$fast)
  const serviceTier = useStore(view.$serviceTier ?? UNKNOWN_TIER)
  const reasoningEffort = useStore(view.$reasoningEffort)
  const reasoningEffortWire = useStore(view.$reasoningEffortWire)
  const reasoningPending = useStore(view.$reasoningEffortPending)
  const defaultEffort = useStore($defaultReasoningEffort)
  const modelSource = useStore($currentModelSource)
  const runtimeId = useStore(view.$runtimeId)
  const viewCwd = useStore(view.$cwd)
  const globalCwd = useStore($currentCwd)
  const { mode: approvalMode, yolo } = useComposerApprovalMode(profile)
  const effectiveCwd = (cwd || viewCwd || globalCwd || '').trim()
  // Subscribed: the project tree loads, and projects get renamed, after the composer mounts.
  const projectName = useStoreSelector($projectTree, () => projectNameForCwd(effectiveCwd))

  const approvalLabels: Record<ApprovalMode, string> = {
    manual: t.shell.approvalMode.manual,
    smart: t.shell.approvalMode.smart,
    off: t.shell.approvalMode.off
  }

  const currentModel = model.model || viewModel

  const customPillLabel = useComposerModelPillLabel({
    compact: false,
    model: currentModel,
    reasoningEffort: reasoningEffort || ''
  })

  return {
    approvalLabel: yolo ? 'YOLO' : approvalMode ? approvalLabels[approvalMode] : t.shell.approvalMode.unread,
    approvalMode,
    effortLabel: resolveEffortSummaryLabel({
      defaultEffort,
      model,
      reasoningEffort,
      reasoningEffortWire,
      reasoningPending
    }),
    modelLabel: resolveModelSummaryLabel({
      currentModel,
      customPillLabel,
      fallbackLabel: t.settings.sections.model,
      fastMode,
      model,
      runtimeId,
      serviceTier
    }),
    nonDefaultApproval: yolo || approvalMode !== 'smart',
    pinnedOverride: view.kind === 'primary' && !runtimeId && modelSource === 'manual' && Boolean(currentModel.trim()),
    projectLabel: effectiveCwd ? projectName || pathLeaf(effectiveCwd) : null
  }
}

/** Slim single-row summary trigger replacing the 4 nowrap pills on compact phones (< 640px).
 *  Always surfaces non-default approval mode alongside model and project context. */
export function ComposerCompactControlsTrigger({
  cwd,
  disabled,
  model,
  onOpen,
  profile
}: {
  cwd?: null | string
  disabled: boolean
  model: ChatBarState['model']
  onOpen: (pressRestore?: FocusRestore | null) => void
  profile?: null | string
}) {
  const { t } = useI18n()
  const summary = useCompactControlsSummary({ cwd, model, profile })
  const press = usePressCapturedOpen(onOpen)

  const ariaParts = [t.composer.sessionControls]

  if (summary.nonDefaultApproval) {
    ariaParts.push(`${t.shell.approvalMode.title}: ${summary.approvalLabel}`)
  }

  ariaParts.push(summary.modelLabel)

  if (summary.effortLabel) {
    ariaParts.push(summary.effortLabel)
  }

  if (summary.projectLabel) {
    ariaParts.push(summary.projectLabel)
  }

  return (
    <Button
      aria-haspopup="dialog"
      aria-label={ariaParts.join(' · ')}
      className="h-(--composer-control-size) min-w-0 flex-1 gap-1.5 rounded-md px-1 text-xs font-normal text-(--ui-text-secondary) hover:bg-(--chrome-action-hover) hover:text-foreground"
      data-approval-mode={summary.approvalMode ?? 'unknown'}
      data-non-default-approval={summary.nonDefaultApproval ? '' : undefined}
      data-slot="composer-compact-summary"
      data-testid="composer-compact-controls-trigger"
      disabled={disabled}
      onClick={press.onClick}
      onPointerDown={press.onPointerDown}
      type="button"
      variant="ghost"
    >
      <span className="flex min-w-0 flex-1 items-center gap-1.5 overflow-hidden">
        {summary.nonDefaultApproval && (
          <span
            className={cn(
              'inline-flex shrink-0 items-center gap-1 rounded px-1.5 py-0.5 text-[0.6875rem] leading-none font-medium',
              summary.approvalMode === 'off'
                ? 'bg-(--ui-accent)/18 text-foreground'
                : 'bg-(--chrome-action-hover) text-foreground'
            )}
            data-testid="composer-compact-approval-badge"
          >
            {summary.approvalMode === 'off' ? (
              <ShieldOff className="size-2.5 shrink-0" />
            ) : (
              <Shield className="size-2.5 shrink-0 opacity-80" />
            )}
            <span>{summary.approvalLabel}</span>
          </span>
        )}
        <span className="min-w-0 truncate text-foreground">{summary.modelLabel}</span>
        {summary.pinnedOverride && (
          <span
            aria-label={t.shell.statusbar.modelPinned}
            className="size-1 shrink-0 rounded-full bg-(--ui-accent)"
            data-testid="model-pinned-dot"
            role="img"
          />
        )}
        {summary.effortLabel && (
          <span className="shrink-0 text-(--ui-text-tertiary)">· {summary.effortLabel}</span>
        )}
        {summary.projectLabel && (
          <span className="min-w-0 shrink truncate text-(--ui-text-tertiary)">· {summary.projectLabel}</span>
        )}
      </span>
      <SlidersHorizontal className="size-3.5 shrink-0 opacity-70" />
    </Button>
  )
}

/** Compact 1-tap icon trigger visible ONLY when the resting summary row is collapsed
 *  (virtual keyboard open or short viewport). Keeps non-default approval mode signaled. */
export function ComposerCompactKeyboardControlsButton({
  active = true,
  disabled,
  onOpen,
  profile
}: {
  active?: boolean
  disabled: boolean
  onOpen: (pressRestore?: FocusRestore | null) => void
  profile?: null | string
}) {
  const { t } = useI18n()
  const { mode: approvalMode, yolo } = useComposerApprovalMode(profile)
  const press = usePressCapturedOpen(onOpen)

  if (!active) {
    return null
  }

  const nonDefaultApproval = yolo || approvalMode !== 'smart'

  const approvalLabel = yolo ? 'YOLO' : approvalMode ? t.shell.approvalMode[approvalMode] : t.shell.approvalMode.unread

  const ariaLabel = nonDefaultApproval
    ? `${t.composer.sessionControls} · ${t.shell.approvalMode.title}: ${approvalLabel}`
    : t.composer.sessionControls

  return (
    <Button
      aria-haspopup="dialog"
      aria-label={ariaLabel}
      className={cn(GHOST_ICON_BTN, 'relative shrink-0 p-0')}
      data-approval-mode={approvalMode ?? 'unknown'}
      data-non-default-approval={nonDefaultApproval ? '' : undefined}
      data-slot="composer-compact-keyboard-trigger"
      data-testid="composer-compact-settings-button"
      disabled={disabled}
      onClick={press.onClick}
      onMouseDown={event => {
        if (hostHas('keepFocusOnPress')) {
          event.preventDefault()
        }
      }}
      onPointerDown={press.onPointerDown}
      size="icon"
      type="button"
      variant="ghost"
    >
      <SlidersHorizontal className="size-4" />
      {nonDefaultApproval && (
        <span
          aria-hidden="true"
          className="absolute top-1.5 right-1.5 size-1.5 rounded-full bg-(--ui-accent)"
          data-testid="composer-approval-alert-dot"
        />
      )}
    </Button>
  )
}

function CompactSheetGitSection({
  clearDraft,
  cwd,
  draftRef,
  guidedChat,
  onCloseSheet,
  sessionId
}: {
  clearDraft?: () => void
  cwd?: null | string
  draftRef?: MutableRefObject<string>
  guidedChat: boolean
  onCloseSheet: () => void
  sessionId?: null | string
}) {
  const fallbackDraftRef = useRef('')

  const row = useComposerCodingRow({
    clearDraft: clearDraft ?? (() => undefined),
    cwd,
    draftRef: draftRef ?? fallbackDraftRef,
    guidedChat,
    onLeave: onCloseSheet,
    sessionId
  })

  const repoPath = row?.repoPath?.trim() || undefined
  const status = useStore(repoStatusForCwd(repoPath))

  // The row's New branch / Start work / Convert actions open the shared worktree dialog rather than
  // calling onOpen, so close on that too: the dialog, and the chat it starts, get the screen.
  useEffect(
    () =>
      $worktreeDialog.listen(state => {
        if (state) {
          onCloseSheet()
        }
      }),
    [onCloseSheet]
  )

  // The row hides itself outside a repo; the section skips its divider too.
  if (!row || !repoPath || !status) {
    return null
  }

  return (
    <div className="border-t border-(--ui-stroke-tertiary) pt-2" data-slot="composer-controls-git-section">
      <CodingStatusRow {...row} />
    </div>
  )
}

export interface ComposerCompactControlsSheetProps {
  active?: boolean
  busy: boolean
  clearDraft?: () => void
  cwd?: null | string
  disabled: boolean
  draftRef?: MutableRefObject<string>
  guidedChat: boolean
  model: ChatBarState['model']
  onChangeCwd?: (cwd: string, sessionId?: string) => Promise<void>
  onCloseAutoFocus: (event: Event) => void
  onOpenChange: (open: boolean) => void
  /** Opens the sheet the way its triggers do (keeping the editor's caret for the close). */
  onRequestOpen: () => void
  open: boolean
  profile?: null | string
  sessionId?: null | string
}

/** Touch-friendly bottom sheet housing Model, Reasoning effort, Workspace, Approvals, and Git status
 *  on compact viewports (< 640px). Reuses the canonical pill controls verbatim. */
export function ComposerCompactControlsSheet({
  active = true,
  busy,
  clearDraft,
  cwd,
  disabled,
  draftRef,
  guidedChat,
  model,
  onChangeCwd,
  onCloseAutoFocus,
  onOpenChange,
  onRequestOpen,
  open,
  profile,
  sessionId
}: ComposerCompactControlsSheetProps) {
  const { t } = useI18n()
  const scope = useComposerScope()
  const composerVisible = useComposerVisible()
  const hasLiveMenu = Boolean(model.modelMenuContent)

  // The `composer.modelPicker` hotkey and an error card's "Switch provider" reach the model menu
  // through ModelPill's listener, and this composer's only ModelPill is inside the sheet, mounted
  // while it is open. Closed, the sheet answers instead: it opens on the Model row, or with no
  // live menu opens the full picker, as the pill would.
  useEffect(
    () =>
      onComposerModelMenuRequest(target => {
        if (!active || !composerVisible || open || disabled || target !== scope.target) {
          return
        }

        if (hasLiveMenu) {
          onRequestOpen()
        } else {
          setModelPickerOpen(true)
        }
      }),
    [active, composerVisible, disabled, hasLiveMenu, onRequestOpen, open, scope.target]
  )

  if (!active) {
    return null
  }

  const hasReasoning = Boolean(model.reasoningMenuContent) && model.supportsReasoning !== false

  return (
    <Sheet onOpenChange={onOpenChange} open={open}>
      <SheetContent
        className="gap-0 p-0"
        data-slot="composer-controls-sheet"
        onCloseAutoFocus={onCloseAutoFocus}
        side="bottom"
      >
        <div aria-hidden="true" className="mx-auto mt-2 h-1 w-9 rounded-full bg-(--ui-stroke-secondary)" />
        <SheetHeader className="px-4 pt-2 pb-1">
          <SheetTitle>{t.composer.sessionControls}</SheetTitle>
          <SheetDescription className="sr-only">{t.composer.sessionControls}</SheetDescription>
        </SheetHeader>
        <div className="flex min-h-0 flex-col gap-1 overflow-y-auto px-4 pb-4">
          <div
            className="flex items-center justify-between gap-3 border-b border-(--ui-stroke-tertiary) py-1"
            data-slot="composer-controls-row"
          >
            <span className="shrink-0 text-xs font-medium text-(--ui-text-secondary)">
              {t.settings.sections.model}
            </span>
            <ModelPill disabled={disabled} model={model} />
          </div>

          {hasReasoning && (
            <div
              className="flex items-center justify-between gap-3 border-b border-(--ui-stroke-tertiary) py-1"
              data-slot="composer-controls-row"
            >
              <span className="shrink-0 text-xs font-medium text-(--ui-text-secondary)">
                {t.shell.modelOptions.effort}
              </span>
              <ReasoningPill disabled={disabled} model={model} />
            </div>
          )}

          <div
            className="flex items-center justify-between gap-3 border-b border-(--ui-stroke-tertiary) py-1"
            data-slot="composer-controls-row"
          >
            <span className="shrink-0 text-xs font-medium text-(--ui-text-secondary)">
              {t.shell.statusbar.toggleWorkspace}
            </span>
            <ComposerProjectPill
              busy={busy}
              cwd={cwd}
              disabled={disabled}
              onChangeCwd={onChangeCwd}
              sessionId={sessionId}
            />
          </div>

          <div className="flex items-center justify-between gap-3 py-1" data-slot="composer-controls-row">
            <span className="shrink-0 text-xs font-medium text-(--ui-text-secondary)">
              {t.shell.statusbar.toggleApprovalMode}
            </span>
            <ComposerApprovalPill disabled={disabled} profile={profile} />
          </div>

          {open && (
            <CompactSheetGitSection
              clearDraft={clearDraft}
              cwd={cwd}
              draftRef={draftRef}
              guidedChat={guidedChat}
              onCloseSheet={() => onOpenChange(false)}
              sessionId={sessionId}
            />
          )}
        </div>
      </SheetContent>
    </Sheet>
  )
}
