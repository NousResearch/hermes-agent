import { type RefObject, useEffect, useRef, useState } from 'react'

import { useContributions } from '@/contrib/react/use-contributions'

import { COMPOSER_AREAS } from '../contrib'

/** A grown row only collapses when the text is comfortably narrower than the 1-row track: without
 *  this margin a draft sitting exactly at the track's edge flips 1-row ⇄ 2-row every frame. */
const COLLAPSE_HYSTERESIS_PX = 24

/** Midpoint between one and two wrapped lines of content, measured inside vertical padding. */
const WRAP_LINE_FACTOR = 1.5
/** Sub-pixel / DPI rounding headroom above the editor's CSS min-height floor. */
const MIN_HEIGHT_HEADROOM_PX = 2

/** Scroll height above which the editor holds wrapped lines rather than a single-row floor. */
function wrapThresholdPx(style: CSSStyleDeclaration, lineHeight: number): number {
  const paddingY = (parseFloat(style.paddingTop) || 0) + (parseFloat(style.paddingBottom) || 0)
  const borderY = (parseFloat(style.borderTopWidth) || 0) + (parseFloat(style.borderBottomWidth) || 0)
  const minHeight = parseFloat(style.minHeight) || 0
  const minScrollHeight =
    style.boxSizing === 'content-box' ? minHeight + paddingY : Math.max(0, minHeight - borderY)

  return Math.max(
    paddingY + lineHeight * WRAP_LINE_FACTOR,
    minScrollHeight > 0 ? minScrollHeight + MIN_HEIGHT_HEADROOM_PX : 0
  )
}

/** The editor's track width with any classic scrollbar added back: a long paste that overflows the
 *  capped editor shows a scrollbar and narrows `clientWidth` on the same frame it starts to wrap,
 *  but the track itself did not narrow, so latching that width would keep the row from collapsing. */
function trackWidth(editor: HTMLElement, style: CSSStyleDeclaration): number {
  const borderX = (parseFloat(style.borderLeftWidth) || 0) + (parseFloat(style.borderRightWidth) || 0)
  const scrollbar = Math.max(0, editor.offsetWidth - editor.clientWidth - borderX)

  return editor.clientWidth + scrollbar
}

/** The editor's single-line width for a string, measured with its own type styles. */
function unwrappedWidth(editor: HTMLElement, text: string): number {
  if (!text) {
    return 0
  }

  const style = getComputedStyle(editor)
  const probe = document.createElement('span')

  probe.textContent = text
  probe.style.position = 'absolute'
  probe.style.visibility = 'hidden'
  probe.style.whiteSpace = 'pre'
  probe.style.pointerEvents = 'none'
  probe.style.fontFamily = style.fontFamily
  probe.style.fontSize = style.fontSize
  probe.style.fontStyle = style.fontStyle
  probe.style.fontWeight = style.fontWeight
  probe.style.letterSpacing = style.letterSpacing
  probe.style.lineHeight = style.lineHeight

  document.body.appendChild(probe)

  const width = probe.getBoundingClientRect().width

  probe.remove()

  return width
}

/**
 * Whether the composer has left its single 50px row.
 *
 * The 1-row layout gives the editor a narrow track; expanding it to full width can make the SAME
 * text fit on one line, so an observer-driven collapse would immediately re-wrap and oscillate.
 * The fix is to remember the 1-row width before expanding and only collapse when the draft is
 * empty or its unwrapped single-line width fits inside that latched width (minus hysteresis).
 * Attachments force the grown layout because their strip sits above the action row.
 */
export function usePortalComposerGrown(
  editorRef: RefObject<HTMLDivElement | null>,
  attachmentCount: number,
  forcedExpanded = false
): boolean {
  const [grown, setGrown] = useState(false)
  // The measurement callback outlives a render; the ref is the current mode, written only here
  // (never mirrored from state in an effect).
  const grownRef = useRef(false)
  // Width of the editor while the row is still in its 1-row track.
  const singleRowWidthRef = useRef(0)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- local, non-atom bookkeeping (grown-row latch)
  useEffect(() => {
    if (forcedExpanded) {
      grownRef.current = false
      singleRowWidthRef.current = 0
      setGrown(false)

      return
    }

    const editor = editorRef.current

    if (!editor) {
      return
    }

    const applyGrown = (next: boolean) => {
      if (grownRef.current === next) {
        return
      }

      grownRef.current = next
      setGrown(next)
    }
    const measure = () => {
      if (attachmentCount > 0) {
        applyGrown(true)

        return
      }

      const style = getComputedStyle(editor)
      const lineHeight = parseFloat(style.lineHeight) || 0
      const text = editor.textContent ?? ''

      if (!grownRef.current) {
        const width = trackWidth(editor, style)

        if (width > 0) {
          singleRowWidthRef.current = width
        }

        if (!text.trim()) {
          return
        }

        if (lineHeight > 0 && editor.scrollHeight > wrapThresholdPx(style, lineHeight)) {
          applyGrown(true)
        }

        return
      }

      if (!text.trim()) {
        applyGrown(false)

        return
      }

      const latched = singleRowWidthRef.current

      if (latched > 0 && !text.includes('\n') && unwrappedWidth(editor, text) <= latched - COLLAPSE_HYSTERESIS_PX) {
        applyGrown(false)
      }
    }

    measure()

    const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(measure)
    // Programmatic draft writes (a queued edit, a restored draft, clearing) do not always emit an
    // input event; watch the text nodes so the row still collapses.
    const mutations = typeof MutationObserver === 'undefined' ? null : new MutationObserver(measure)

    observer?.observe(editor)
    mutations?.observe(editor, { characterData: true, childList: true, subtree: true })
    editor.addEventListener('input', measure)

    return () => {
      observer?.disconnect()
      mutations?.disconnect()
      editor.removeEventListener('input', measure)
    }
  }, [attachmentCount, editorRef, forcedExpanded])

  return grown
}

/**
 * Whether the card is in its two-row layout: the measured grown row (a wrapped draft, attachments),
 * or a plugin's own composer control. A contribution in `composer.leading` / `composer.actions` is
 * an icon the single row has no room for — the input's 6rem floor and the model name's truncation
 * are what gave way (HADESK-626) — and a plugin may reorder itself deeper into the lane with its own
 * `order` (hermes-desktop-camera), so no measurement can predict it. A slot mounts only what carries
 * `render`; a data row in the same area is not UI.
 */
export function usePortalComposerExpanded(
  editorRef: RefObject<HTMLDivElement | null>,
  attachmentCount: number
): boolean {
  const leading = useContributions(COMPOSER_AREAS.leading)
  const contributed = useContributions(COMPOSER_AREAS.actions)
  const hasPluginControl = leading.some(c => c.render != null) || contributed.some(c => c.render != null)
  const grown = usePortalComposerGrown(editorRef, attachmentCount, hasPluginControl)

  return hasPluginControl || grown
}
