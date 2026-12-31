import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import { useEffect, useRef } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { useTourMarker } from '@/app/chat/tour-marker'
import { ModelMenuCloseContext } from '@/app/shell/model-menu-panel'
import { isElementInHiddenPane } from '@/components/pane-shell/pane-visibility'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { DropdownMenu, DropdownMenuContent, DropdownMenuTrigger } from '@/components/ui/dropdown-menu'
import { GlyphSpinner } from '@/components/ui/glyph-spinner'
import { releaseTypingFocus } from '@/components/ui/keyboard-first'
import { HOVERABLE_TIP_DELAY_MS, Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { contextBudgetLabel, contextPickBase } from '@/lib/context-variant'
import { ChevronDown } from '@/lib/icons'
import { formatModelPillLabel, providerDisplayName } from '@/lib/model-status-label'
import { cn } from '@/lib/utils'
import { $currentModelSource, setModelPickerOpen } from '@/store/session'
import { usePortalShell } from '@/store/shell-variant'
import { $unansweredChanges, unansweredKey } from '@/store/unanswered-changes'

import { useComposerModelPillLabel } from './contrib'
import { onComposerModelMenuRequest } from './focus'
import { RICH_INPUT_SLOT } from './rich-editor'
import { useComposerScope } from './scope'
import type { ChatBarState } from './types'
import { usePaneGatedMenu } from './use-pane-gated-menu'

// `shrink` (not `shrink-0`) with a truncating label: the pill is the one
// control in the row that can give width back continuously, so it absorbs the
// squeeze between collapse stages instead of pushing Send past the edge.
// Labels over 32 characters also get a bounded cap while shorter labels stay
// content-sized (#172952, superseding the uncapped #49340 behavior there).
const MODEL_PILL_LABEL_MAX_CHARS = 32
// Tailwind needs a static class literal; keep it in sync with the threshold above.
const MODEL_PILL_LABEL_CAP_CLASS = 'max-w-[32ch]'
const UNKNOWN_TIER = atom('')

const PILL = cn(
  'h-(--composer-control-size) min-w-0 shrink gap-1 rounded-md px-2 text-xs font-normal',
  'text-(--ui-text-tertiary) hover:bg-(--chrome-action-hover) hover:text-foreground'
)

/**
 * Composer model selector — the relocated status-bar pill. Reuses the live
 * `model.options` dropdown (`modelMenuContent`) verbatim; falls back to the
 * full picker when the gateway is closed and no live menu exists.
 *
 * Display follows THIS surface's SessionView (primary or tile) — never the
 * primary-only globals — so side-by-side panes each show their own model.
 */
export function ModelPill({
  compact = false,
  disabled,
  model
}: {
  compact?: boolean
  disabled: boolean
  model: ChatBarState['model']
}) {
  const copy = useI18n().t.shell.statusbar
  const portal = usePortalShell()
  // Two return branches below, one handle: only ever one of them mounts.
  const tourMarker = useTourMarker('model-pill')
  const view = useSessionView()
  // Prefer the chat-bar snapshot (already view-scoped by ChatView); fall back
  // to the live SessionView atoms so a mid-flight session.info still paints.
  const viewModel = useStore(view.$model)
  const viewProvider = useStore(view.$provider)
  const currentModel = model.model || viewModel
  const currentProvider = model.provider || viewProvider
  const fastMode = useStore(view.$fast)
  const serviceTier = useStore(view.$serviceTier ?? UNKNOWN_TIER)
  const reasoningEffort = useStore(view.$reasoningEffort)
  const modelSource = useStore($currentModelSource)
  const runtimeId = useStore(view.$runtimeId)
  const waiting = useStore($unansweredChanges).includes(unansweredKey('reply', runtimeId))
  const menu = usePaneGatedMenu({ keepsKeyboard: true, shut: waiting })
  const { paneVisible, setOpen } = menu

  useEffect(() => {
    if (disabled) {
      setOpen(false)
    }
  }, [disabled, setOpen])
  const restoreSelection = useRef<(() => void) | null>(null)
  const scope = useComposerScope()
  const hasLiveMenu = Boolean(model.modelMenuContent)

  // The `composer.modelPicker` hotkey, routed to exactly one surface (the pane
  // under the pointer, else the active composer — see requestModelMenuToggle).
  // Toggles the live dropdown; with no live menu (gateway closed) it opens the
  // full picker dialog, same as clicking the pill.
  useEffect(
    () =>
      onComposerModelMenuRequest(target => {
        if (target !== scope.target || disabled || !paneVisible) {
          return
        }

        if (hasLiveMenu) {
          const editor = document.activeElement
          const selection = window.getSelection()

          if (
            editor instanceof HTMLElement &&
            editor.dataset.slot === RICH_INPUT_SLOT &&
            selection?.anchorNode &&
            selection.focusNode &&
            editor.contains(selection.anchorNode) &&
            editor.contains(selection.focusNode)
          ) {
            const { anchorNode, anchorOffset, focusNode, focusOffset } = selection

            restoreSelection.current = () => {
              if (
                !editor.isConnected ||
                isElementInHiddenPane(editor) ||
                !editor.contains(anchorNode) ||
                !editor.contains(focusNode)
              ) {
                return
              }

              editor.focus({ preventScroll: true })
              window.getSelection()?.setBaseAndExtent(anchorNode, anchorOffset, focusNode, focusOffset)
            }
          }

          setOpen(prev => !prev)
        } else {
          setModelPickerOpen(true)
        }
      }),
    [scope.target, disabled, hasLiveMenu, paneVisible, setOpen]
  )

  // The composer pick is sticky: a manual selection is pinned and every NEW
  // chat uses it instead of the Settings → Model default — silently, which has
  // cost users real money on a forgotten paid-model pick (#62055). Surface the
  // pin whenever a draft (no live session) is running on a manual override. A
  // live session's footer reflects that session's model, so no badge there.
  // Tiles always have a runtime — pin badge is primary-draft only.
  const pinnedOverride =
    view.kind === 'primary' && !runtimeId && modelSource === 'manual' && Boolean(currentModel.trim())

  // The model resolves a beat after the gateway/session comes up. Rather than
  // flash a literal "No model", show a quiet loader (inherits the pill text
  // color at half opacity) until a model lands.
  //
  // A `composer.modelPill` provider may override the LABEL (compact reasoning
  // label, custom naming) — the pill keeps its chrome, pin dot, and menu; only
  // the text changes, and a provider that declines leaves the core label.
  const pillLabel = useComposerModelPillLabel({ compact, model: currentModel, reasoningEffort: reasoningEffort || '' })

  // Portal keeps one caret per lane: beside the Effort pill the model caret is hidden by CSS
  // (`data-caret-hidden`), never dropped from the DOM, so a narrow lane that folds Effort into
  // `…` can show it again.
  const hideCaret = portal && !compact && Boolean(model.reasoningMenuContent) && model.supportsReasoning !== false
  const label = (
    <ModelPillLabel
      compact={compact}
      currentModel={currentModel}
      fastMode={fastMode}
      model={model}
      pillLabel={pillLabel}
      pinnedLabel={copy.modelPinned}
      pinnedOverride={pinnedOverride}
      runtimeId={runtimeId}
      serviceTier={serviceTier}
    />
  )

  // Compact (floating composer): a snug square holding just the chevron — no pill
  // padding, sized to match the other composer icon buttons.
  const pillClass = compact
    ? cn(
        'size-(--composer-control-size) shrink-0 justify-center gap-0 rounded-md p-0',
        'text-(--ui-text-tertiary) hover:bg-(--chrome-action-hover) hover:text-foreground'
      )
    : PILL

  const baseTitle = currentProvider
    ? copy.modelTitle(providerDisplayName(currentProvider), currentModel || copy.modelNone)
    : `${copy.switchModel}: ${currentModel || copy.modelNone}`

  const title = pinnedOverride ? `${baseTitle} — ${copy.modelPinned}` : baseTitle
  const fallbackTitle = `${copy.openModelPicker}: ${title}`

  if (!model.modelMenuContent) {
    return (
      <Tip delayDuration={HOVERABLE_TIP_DELAY_MS} hoverable label={fallbackTitle} side="top">
        <Button
          aria-label={fallbackTitle}
          className={pillClass}
          data-caret-hidden={hideCaret ? 'true' : undefined}
          data-testid="model-pill"
          data-tour={tourMarker}
          disabled={disabled}
          onClick={() => paneVisible && setModelPickerOpen(true)}
          type="button"
          variant="ghost"
        >
          {label}
        </Button>
      </Tip>
    )
  }

  // Closing the menu ends its claim on the keyboard: Radix restores focus to
  // this pill (a toolbar button), so without the release the Enter that
  // committed a model also swallows whatever you type next.
  const setMenuOpen = (next: boolean) => {
    setOpen(next)

    // Handing the keyboard back to a visible composer is right for a user
    // dismissal. A close forced by the pane hiding must not touch focus: the
    // new tab already owns it, and the old composer is inert behind it.
    if (!next && paneVisible) {
      releaseTypingFocus()
    }
  }

  return (
    <DropdownMenu modal={!portal} onOpenChange={setMenuOpen} open={menu.open}>
      <Tip delayDuration={HOVERABLE_TIP_DELAY_MS} hoverable label={title} side="top">
        <DropdownMenuTrigger asChild>
          <Button
            aria-label={title}
            className={pillClass}
            data-caret-hidden={hideCaret ? 'true' : undefined}
            data-testid="model-pill"
            data-tour={tourMarker}
            disabled={disabled}
            type="button"
            variant="ghost"
          >
            {label}
          </Button>
        </DropdownMenuTrigger>
      </Tip>
      <DropdownMenuContent
        align="end"
        className="w-72 p-0"
        data-model-picker-surface="true"
        onCloseAutoFocus={event => {
          // Check visibility first: under route-cover (`content-visibility: hidden`),
          // `isElementInHiddenPane` is false, so restoring selection or letting
          // Radix refocus the pill would steal focus back into a hidden tab/route.
          if (!paneVisible) {
            restoreSelection.current = null
            event.preventDefault()

            return
          }

          if (restoreSelection.current) {
            event.preventDefault()
            restoreSelection.current()
            restoreSelection.current = null
          }
        }}
        onInteractOutside={() => {
          restoreSelection.current = null
        }}
        side="top"
        sideOffset={8}
      >
        <ModelMenuCloseContext.Provider value={() => setMenuOpen(false)}>
          {model.modelMenuContent}
        </ModelMenuCloseContext.Provider>
      </DropdownMenuContent>
    </DropdownMenu>
  )
}

function ModelPillLabel({
  compact,
  currentModel,
  fastMode,
  model,
  pillLabel,
  pinnedLabel,
  pinnedOverride,
  runtimeId,
  serviceTier
}: {
  compact: boolean
  currentModel: string
  fastMode: boolean
  model: ChatBarState['model']
  pillLabel: null | string | undefined
  pinnedLabel: string
  pinnedOverride: boolean
  runtimeId: null | string
  serviceTier: string
}) {
  if (compact) {
    return <ChevronDown className="portal-composer-pill-caret size-3.5 shrink-0 opacity-70" />
  }

  // A `…-900k` pick is the base model with the larger window: name the base, chip the window (the picker's chip).
  const shownModel = contextPickBase(currentModel) ?? currentModel
  const labelText =
    pillLabel ??
    formatModelPillLabel(shownModel, {
      fastMode,
      listed: model.listedModels,
      requireCapabilities: !runtimeId,
      serviceTier,
      supportsFast: model.supportsFast,
      supportsUltrafast: model.supportsUltrafast
    })
  const constrainLabel = Array.from(labelText).length > MODEL_PILL_LABEL_MAX_CHARS

  return (
    <>
      {currentModel.trim() ? (
        <span
          className={cn('portal-composer-model-name min-w-0 truncate', constrainLabel && MODEL_PILL_LABEL_CAP_CLASS)}
        >
          {labelText}
        </span>
      ) : (
        <GlyphSpinner className="opacity-50" spinner="braille" />
      )}
      {pillLabel ? null : <ContextChip model={currentModel} tokens={model.contextWindow} />}
      {pinnedOverride && (
        <span
          aria-label={pinnedLabel}
          className="size-1 shrink-0 rounded-full bg-(--ui-accent)"
          data-testid="model-pinned-dot"
          role="img"
        />
      )}
      <ChevronDown className="portal-composer-pill-caret size-2.5 shrink-0 opacity-50" />
    </>
  )
}

/** The picker's budget chip beside a `…-900k` pick's base name; nothing for any other model. */
function ContextChip({ model, tokens }: { model: string; tokens?: null | number }) {
  return contextPickBase(model) === null ? null : (
    <Badge className="shrink-0 uppercase tracking-wide" data-testid="model-pill-context" size="xs" variant="outline">
      {contextBudgetLabel(tokens)}
    </Badge>
  )
}
