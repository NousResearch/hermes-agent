import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import { useCallback, useEffect, useRef } from 'react'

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
import { useShortViewport } from '@/lib/short-viewport'
import { $touchPointer } from '@/lib/touch-interaction'
import { cn } from '@/lib/utils'
import { $currentModelSource, setModelPickerOpen } from '@/store/session'
import { usePortalShell } from '@/store/shell-variant'
import { $unansweredChanges, unansweredKey } from '@/store/unanswered-changes'

import { useComposerModelPillLabel } from './contrib'
import { type ComposerTarget, onComposerModelMenuRequest } from './focus'
import { RICH_INPUT_SLOT } from './rich-editor'
import { useComposerScope } from './scope'
import { pillIsIconOnly } from './short-height'
import type { ChatBarState } from './types'
import { usePaneGatedMenu } from './use-pane-gated-menu'

/** Which composers currently have their model menu open, by composer scope target.
 *  A single shared boolean let one pane speak for every pane: opening a menu there kept a *different* pane's
 *  short-height collapse from minimizing, and unmounting any pill cleared the state for a menu that was still open.
 *  The owner is the composer target the hotkey and the focus bus already route by. */
export const $composerModelMenuOpen = atom<ReadonlySet<ComposerTarget>>(new Set())

/** Claim or release ``owner``'s menu. Rewrites the set so subscribers re-render on a real change only. */
export function setComposerModelMenuOpen(owner: ComposerTarget, open: boolean): void {
  const owners = $composerModelMenuOpen.get()

  if (owners.has(owner) === open) {
    return
  }

  const next = new Set(owners)

  if (open) {
    next.add(owner)
  } else {
    next.delete(owner)
  }

  $composerModelMenuOpen.set(next)
}

/** Whether THIS composer's model menu is open. */
export function useComposerModelMenuOpen(owner: ComposerTarget): boolean {
  return useStore($composerModelMenuOpen).has(owner)
}

// `shrink` (not `shrink-0`) with a truncating label: the pill is the one
// control in the row that can give width back continuously, so it absorbs the
// squeeze between collapse stages instead of pushing Send past the edge.
// No `max-w-*` cap: the pill sizes to its label, so a long model name only
// truncates when the row is genuinely out of room (#49340) — not at an
// arbitrary 160px.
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
  const touchPointer = useStore($touchPointer)
  const short = useShortViewport()
  const portal = usePortalShell()
  // The phone footer may yield its model label to quota values. Keep the
  // current choice readable at normal height; if a short viewport keeps an
  // already-open compact pill mounted, drop back to the chevron.
  const iconOnly = pillIsIconOnly(compact, touchPointer, short)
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
  const scope = useComposerScope()
  const waiting = useStore($unansweredChanges).includes(unansweredKey('reply', runtimeId))
  const menu = usePaneGatedMenu({ keepsKeyboard: true, shut: waiting })
  const { paneVisible, setOpen } = menu

  // Every transition goes through here — Radix's onOpenChange and the hotkey alike — so this composer's claim can
  // never disagree with the mounted menu. A hotkey that only set the open state left the claim unset, and the
  // short-height row then unmounted the menu it had just opened.
  const setMenuOpen = useCallback(
    (next: boolean) => {
      setOpen(next)
      setComposerModelMenuOpen(scope.target, next)

      // Closing the menu ends its claim on the keyboard: Radix restores focus to this pill (a toolbar button), so
      // without the release the Enter that committed a model also swallows whatever you type next. A close forced
      // by the pane hiding must not touch focus: the new tab already owns it, and the old composer is inert behind it.
      if (!next && paneVisible) {
        releaseTypingFocus()
      }
    },
    [paneVisible, scope.target, setOpen]
  )

  // Keep the claim aligned with the pane-gated open state: hiding the pane closes the menu inside
  // `usePaneGatedMenu` without going through `setMenuOpen`, and a stray claim would hold this row open.
  useEffect(() => {
    setComposerModelMenuOpen(scope.target, menu.open)
  }, [menu.open, scope.target])

  // A pill that becomes disabled closes its menu through the same path: dropping
  // only the local state would leave this composer's short-height claim set under
  // a menu that is no longer mounted.
  useEffect(() => {
    if (disabled) {
      setMenuOpen(false)
    }
  }, [disabled, setMenuOpen])

  // An unmount releases its OWN claim and no other: clearing the whole registry here closed a state that a
  // neighbouring composer's still-open menu depended on.
  useEffect(() => () => setComposerModelMenuOpen(scope.target, false), [scope.target])
  const restoreSelection = useRef<(() => void) | null>(null)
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

          setMenuOpen(!menu.open)
        } else {
          setModelPickerOpen(true)
        }
      }),
    [disabled, hasLiveMenu, menu.open, paneVisible, scope.target, setMenuOpen]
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
  // `…` can show it again. The caret follows the same answer as the pill's own width decision.
  const hideCaret = portal && !iconOnly && Boolean(model.reasoningMenuContent) && model.supportsReasoning !== false
  const label = (
    <ModelPillLabel
      compact={iconOnly}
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

  // Non-touch compact mode keeps its snug icon button. Touch uses the normal
  // truncating/shrinking pill, so Send and the other controls keep their room.
  const pillClass = iconOnly
    ? cn(
        'size-(--composer-control-size) shrink-0 justify-center gap-0 rounded-md p-0',
        'text-(--ui-text-tertiary) hover:bg-(--chrome-action-hover) hover:text-foreground'
      )
    : PILL

  const baseTitle = currentProvider
    ? copy.modelTitle(providerDisplayName(currentProvider), currentModel || copy.modelNone)
    : copy.switchModel

  const title = pinnedOverride ? `${baseTitle} — ${copy.modelPinned}` : baseTitle

  if (!model.modelMenuContent) {
    return (
      <Tip
        delayDuration={HOVERABLE_TIP_DELAY_MS}
        hoverable
        label={pinnedOverride ? `${copy.openModelPicker} — ${copy.modelPinned}` : copy.openModelPicker}
        side="top"
      >
        <Button
          aria-label={copy.openModelPicker}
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

  return (
    <>
      {currentModel.trim() ? (
        <span className="portal-composer-model-name truncate">
          {pillLabel ??
            formatModelPillLabel(shownModel, {
              fastMode,
              listed: model.listedModels,
              requireCapabilities: !runtimeId,
              serviceTier,
              supportsFast: model.supportsFast,
              supportsUltrafast: model.supportsUltrafast
            })}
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
