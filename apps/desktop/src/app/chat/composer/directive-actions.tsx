/**
 * Hover actions for directive chips in a composer.
 *
 * A directive chip (`@url:`, `@session:`, …) reads as the thing it points at
 * and is coloured like one, but a composer is an editor — a click inside the
 * contenteditable only places the caret, so there's no way to *act* on the
 * reference. Instead, hovering a chip whose kind has an action floats a small
 * pill above it that runs it.
 *
 * The kind → action table (`DIRECTIVE_ACTIONS`) lives in `directive-text`, so
 * it is shared with the sent-message chip: one entry lights up both surfaces.
 */
import { type RefObject, useCallback, useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'

import { AnnotationFallbackPopover } from '@/components/assistant-ui/annotation-fallback-popover'
import { DIRECTIVE_ACTIONS, type DirectiveAction } from '@/components/assistant-ui/directive-text'
import { composerFloatingPill } from '@/components/chat/composer-dock'
import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import { layoutRect, onBrowserZoomSettled } from '@/lib/browser-zoom'
import { wantsNativeBrowser } from '@/lib/external-link'
import {
  openResponseAnnotations,
  parseResponseAnnotations,
  type ResponseAnnotations
} from '@/lib/response-annotations'
import { cn } from '@/lib/utils'

/** Moving between the chip and the pill crosses a gap where neither is hovered.
 *  Long enough that a pointer travelling diagonally across that gap reaches the
 *  pill's own hover before the grace window closes; still reads as instant when
 *  leaving the chip for good. */
const HIDE_DELAY_MS = 500

/** The actionable directive chip under `target` that also belongs to `editor`,
 *  if there is one. */
function actionableChipAt(target: EventTarget | null, editor: HTMLElement): HTMLElement | null {
  const chip = target instanceof Element ? target.closest<HTMLElement>('[data-ref-kind]') : null
  const kind = chip?.dataset.refKind

  return chip && kind && chip.dataset.refId && editor.contains(chip) && DIRECTIVE_ACTIONS[kind] ? chip : null
}

interface Anchor {
  action: DirectiveAction
  chip: HTMLElement
  left: number
  top: number
  value: string
}

function anchorFor(chip: HTMLElement): Anchor | null {
  const value = chip.dataset.refId
  const action = chip.dataset.refKind ? DIRECTIVE_ACTIONS[chip.dataset.refKind] : undefined

  if (!value || !action || !chip.isConnected) {
    return null
  }

  const rect = layoutRect(chip)

  return { action, chip, left: rect.left, top: rect.top, value }
}

/**
 * Renders the action pill for whichever actionable chip in `editorRef` is
 * hovered.
 *
 * Listeners bind to `document`, not the editor, so mount timing can't strand
 * them: the edit composer's contenteditable isn't reliably attached when this
 * effect first runs, and a document listener that reads the editor lazily works
 * regardless. Each instance filters to its own editor, so the docked and edit
 * composers never show two pills for one chip.
 */
export function ComposerDirectiveActions({ editorRef }: { editorRef: RefObject<HTMLElement | null> }) {
  const { t } = useI18n()
  const [anchor, setAnchor] = useState<Anchor | null>(null)
  const [fallbackAnnotation, setFallbackAnnotation] = useState<{
    anchor: { bottom: number; left: number; top: number }
    chip: HTMLElement
    data: ResponseAnnotations
    opener: HTMLElement | null
  } | null>(null)
  const fallbackRef = useRef(fallbackAnnotation)
  fallbackRef.current = fallbackAnnotation
  const hideTimerRef = useRef<number | undefined>(undefined)

  const closeFallback = useCallback((restoreFocus = false) => {
    const opener = fallbackRef.current?.opener
    setFallbackAnnotation(null)

    if (restoreFocus && opener?.isConnected) {
      opener.focus({ preventScroll: true })
    }
  }, [])

  const cancelHide = useCallback(() => {
    window.clearTimeout(hideTimerRef.current)
  }, [])

  const hideSoon = useCallback(() => {
    cancelHide()
    hideTimerRef.current = window.setTimeout(() => setAnchor(null), HIDE_DELAY_MS)
  }, [cancelHide])

  useEffect(() => {
    const onActivateAnnotation = (event: MouseEvent | KeyboardEvent) => {
      if (event instanceof KeyboardEvent && event.key !== 'Enter' && event.key !== ' ') {
        return
      }

      const editor = editorRef.current
      const chip = editor && actionableChipAt(event.target, editor)

      if (!editor || chip?.dataset.refKind !== 'annotation') {
        return
      }

      event.preventDefault()
      event.stopPropagation()
      const rect = chip.getBoundingClientRect()
      const remove = event.target instanceof Element && Boolean(event.target.closest('[data-annotation-remove]'))
      const wasOpenForChip = fallbackRef.current?.chip === chip
      const claimed = openResponseAnnotations({ value: chip.dataset.refId!, editable: true, anchor: rect, remove })
      setAnchor(null)

      if (claimed) {
        setFallbackAnnotation(null)

        return
      }

      if (remove) {
        setFallbackAnnotation(null)
        chip.remove()
        editor.dispatchEvent(new Event('input', { bubbles: true }))
        editor.focus({ preventScroll: true })

        return
      }

      if (wasOpenForChip) {
        setFallbackAnnotation(null)

        return
      }

      const parsed = parseResponseAnnotations(chip.dataset.refId!)

      if (parsed) {
        const opener =
          event.target instanceof Element ? event.target.closest<HTMLElement>('[data-annotation-open]') ?? chip : chip
        setFallbackAnnotation({ anchor: layoutRect(chip), chip, data: parsed, opener })
      }
    }

    const onPointerOver = (event: PointerEvent) => {
      const editor = editorRef.current
      const chip = editor && actionableChipAt(event.target, editor)

      if (chip?.dataset.refKind === 'annotation') {
        if (!(event.relatedTarget instanceof Node) || !chip.contains(event.relatedTarget)) {
          openResponseAnnotations({ value: chip.dataset.refId!, editable: true, anchor: chip.getBoundingClientRect(), interaction: 'hover' })
        }
        return
      }
      if (!chip) { return }

      cancelHide()
      setAnchor(current => (current?.chip === chip ? current : anchorFor(chip)))
    }

    const onPointerOut = (event: PointerEvent) => {
      const editor = editorRef.current
      const chip = editor && actionableChipAt(event.target, editor)

      // Only this editor's chip departures start the grace window. The pill
      // owns its own boundary; internal pill or unrelated document transitions
      // must neither dismiss a hovered action nor postpone an existing leave.
      if (!chip || !editor || chip === actionableChipAt(event.relatedTarget, editor)) {
        return
      }

      if (chip.dataset.refKind === 'annotation') {
        openResponseAnnotations({ value: chip.dataset.refId!, editable: true, interaction: 'leave' })
        return
      }
      hideSoon()
    }

    const onAnnotationFocus = (event: FocusEvent) => {
      const editor = editorRef.current
      const chip = editor && actionableChipAt(event.target, editor)
      if (chip?.dataset.refKind === 'annotation' && !(event.relatedTarget instanceof Node && chip.contains(event.relatedTarget))) {
        openResponseAnnotations({ value: chip.dataset.refId!, editable: true, anchor: chip.getBoundingClientRect(), interaction: event.type === 'focusin' ? 'focus' : 'leave' })
      }
    }

    // The chip can move or vanish under a parked pointer: the editor scrolls,
    // the window resizes, or the user deletes the reference the pill points at.
    const reanchor = () => setAnchor(current => (current ? anchorFor(current.chip) : null))

    document.addEventListener('focusin', onAnnotationFocus)
    document.addEventListener('focusout', onAnnotationFocus)
    document.addEventListener('pointerover', onPointerOver)
    document.addEventListener('click', onActivateAnnotation, true)
    document.addEventListener('keydown', onActivateAnnotation, true)
    document.addEventListener('pointerout', onPointerOut)
    window.addEventListener('scroll', reanchor, true)
    window.addEventListener('resize', reanchor)
    const unsubscribeZoom = onBrowserZoomSettled(reanchor)

    return () => {
      unsubscribeZoom()
      document.removeEventListener('focusin', onAnnotationFocus)
      document.removeEventListener('focusout', onAnnotationFocus)
      document.removeEventListener('pointerover', onPointerOver)
      document.removeEventListener('click', onActivateAnnotation, true)
      document.removeEventListener('keydown', onActivateAnnotation, true)
      document.removeEventListener('pointerout', onPointerOut)
      window.removeEventListener('scroll', reanchor, true)
      window.removeEventListener('resize', reanchor)
      window.clearTimeout(hideTimerRef.current)
    }
  }, [cancelHide, editorRef, hideSoon])

  useEffect(() => {
    const editor = editorRef.current
    const chip = fallbackAnnotation?.chip

    if (!editor || !chip) {
      return
    }

    if (!chip.isConnected || !editor.contains(chip)) {
      setFallbackAnnotation(null)

      return
    }

    // Dismiss the draft fallback immediately if a keyboard chat switch or
    // programmatic draft replacement detaches the chip from the mounted editor.
    const observer = new MutationObserver(() => {
      if (!chip.isConnected || !editor.contains(chip)) {
        setFallbackAnnotation(null)
      }
    })
    observer.observe(editor, { childList: true, subtree: true })

    return () => observer.disconnect()
  }, [editorRef, fallbackAnnotation])

  const fallbackPopover = fallbackAnnotation ? (
    <AnnotationFallbackPopover
      anchor={fallbackAnnotation.anchor}
      anchorElement={fallbackAnnotation.chip}
      data={fallbackAnnotation.data}
      onClose={closeFallback}
      opener={fallbackAnnotation.opener}
    />
  ) : null

  if (!anchor) {
    return fallbackPopover
  }

  return (
    <>
      {createPortal(
        <div
          className="fixed z-(--z-over-modal) -translate-y-full pb-1"
          data-modal-inert=""
          data-slot="composer-directive-action"
          data-value={anchor.value}
          onMouseEnter={cancelHide}
          onMouseLeave={hideSoon}
          style={{ left: anchor.left, top: anchor.top }}
        >
          <button
            className={cn(composerFloatingPill, 'shadow-nous')}
            // The pill is the composer's stand-in for clicking the link, so it
            // honours the same convention: ⌘/Ctrl-click escapes to the system
            // browser instead of the in-app pane.
            onAuxClick={event => {
              // Middle-click never fires `click`; it's the other half of the
              // open-elsewhere convention.
              if (event.button === 1) {
                anchor.action.run(anchor.value, { native: true })
                setAnchor(null)
              }
            }}
            onClick={event => {
              anchor.action.run(anchor.value, { native: wantsNativeBrowser(event.nativeEvent) })
              setAnchor(null)
            }}
            // Never let the press reach the editor: mousedown inside a
            // contenteditable moves the caret and can collapse a selection the user
            // still wants, and the edit composer treats a blur as "cancel".
            onMouseDown={event => event.preventDefault()}
            type="button"
          >
            <Codicon className="shrink-0 opacity-70" name={anchor.action.icon} size="0.75rem" />
            {anchor.action.label(t)}
          </button>
        </div>,
        document.body
      )}
      {fallbackPopover}
    </>
  )
}
