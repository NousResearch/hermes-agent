import { type RefObject, useEffect, useRef, useState } from 'react'

import { useContributions } from '@/contrib/react/use-contributions'
import { hasNativeResizeObserver } from '@/lib/native-observer'

import { COMPOSER_AREAS } from '../contrib'
import { composerPlainText, isEditorEmpty } from '../rich-editor'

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

/** Whether the draft holds a hard line break. A Shift+Enter line (or a dictated transcript appended
 *  to a draft) lives in the DOM as a <br>, which `textContent` drops: read the draft the way the
 *  composer serializes it, or a short two-line draft measures as one line that fits, collapses,
 *  overflows the single row, grows again, and flips every frame. One trailing break is not a second
 *  line (the browser paints none until something follows it). */
function hasLineBreak(editor: HTMLElement, text: string): boolean {
  if (text.includes('\n')) {
    return true
  }

  const br = editor.querySelector('br')

  if (!br) {
    return false
  }

  // Text or another break right after the first one settles it. That is nearly every multi-line
  // draft, and serializing a long one to learn the same cost milliseconds on every key.
  const next = br.nextSibling

  if (next?.nodeName === 'BR' || (next?.nodeType === Node.TEXT_NODE && next.textContent)) {
    return true
  }

  return composerPlainText(editor).replace(/\n$/, '').includes('\n')
}

let measureContext: null | OffscreenCanvasRenderingContext2D = null

/** Whether a canvas, set in the editor's font, already measures `text` wider than `width`. It never
 *  touches the page, where the exact probe below costs a style and layout pass of its own. False
 *  also means "cannot tell": the caller then asks the probe. */
function surelyWiderThan(editor: HTMLElement, text: string, width: number): boolean {
  if (typeof OffscreenCanvas === 'undefined') {
    return false
  }

  measureContext ??= new OffscreenCanvas(1, 1).getContext('2d')

  const { font, letterSpacing } = getComputedStyle(editor)

  if (!measureContext || !font) {
    return false
  }

  measureContext.font = font
  measureContext.letterSpacing = letterSpacing === 'normal' ? '0px' : letterSpacing

  return measureContext.measureText(text).width > width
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
  // Exact single-line prefix already proven wider than `latched - COLLAPSE_HYSTERESIS_PX` for the
  // current latched width. Appending characters onto that prefix can never make it narrower, so
  // forward typing skips `getComputedStyle` + `document.body` probe layout completely.
  const tooWidePrefixRef = useRef<null | string>(null)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- local, non-atom bookkeeping (grown-row latch)
  useEffect(() => {
    if (forcedExpanded) {
      grownRef.current = false
      singleRowWidthRef.current = 0
      tooWidePrefixRef.current = null
      setGrown(false)

      return
    }

    const editor = editorRef.current

    if (!editor) {
      return
    }

    let lastText: null | string = null
    let lastScrollHeight = -1
    let lastClientWidth = -1

    const resetSnapshot = () => {
      lastText = null
      lastScrollHeight = -1
      lastClientWidth = -1
    }

    const applyGrown = (next: boolean) => {
      if (grownRef.current === next) {
        return
      }

      grownRef.current = next
      tooWidePrefixRef.current = null
      resetSnapshot()
      setGrown(next)
    }

    const measureGrown = (text: string, fromResize: boolean) => {
      if (isEditorEmpty(editor)) {
        applyGrown(false)

        return
      }

      // Multi-line drafts always stay grown: no layout or probe needed.
      if (hasLineBreak(editor, text)) {
        lastText = text

        return
      }

      const latched = singleRowWidthRef.current

      if (latched <= 0) {
        return
      }

      if (fromResize) {
        tooWidePrefixRef.current = null
      } else if (
        text === lastText ||
        (tooWidePrefixRef.current !== null && text.startsWith(tooWidePrefixRef.current))
      ) {
        lastText = text

        return
      }

      lastText = text

      // Wider than the whole track by the canvas leaves the full hysteresis as margin for the two
      // measurers to disagree in. Every collapse is still decided by the exact probe.
      if (surelyWiderThan(editor, text, latched) || unwrappedWidth(editor, text) > latched - COLLAPSE_HYSTERESIS_PX) {
        tooWidePrefixRef.current = text
      } else {
        applyGrown(false)
      }
    }

    const measureSingleRow = (text: string, fromResize: boolean) => {
      if (!fromResize && !text.trim() && singleRowWidthRef.current > 0) {
        lastText = text

        return
      }

      // Single-row mode: coalesce duplicate MutationObserver + input callbacks for the same edit.
      const currentClientWidth = editor.clientWidth
      const currentScrollHeight = editor.scrollHeight

      if (
        !fromResize &&
        text === lastText &&
        currentScrollHeight === lastScrollHeight &&
        currentClientWidth === lastClientWidth
      ) {
        return
      }

      lastText = text
      lastScrollHeight = currentScrollHeight
      lastClientWidth = currentClientWidth

      const style = getComputedStyle(editor)
      const width = trackWidth(editor, style)

      // While dictating the body is a full-width column: that width is not the 1-row track's, and
      // latching it would let a transcript that only fits the wide field collapse the grown row.
      if (width > 0 && width !== singleRowWidthRef.current && !editor.closest('[data-dictating]')) {
        singleRowWidthRef.current = width
        tooWidePrefixRef.current = null
      }

      if (isEditorEmpty(editor)) {
        return
      }

      const lineHeight = parseFloat(style.lineHeight) || 0

      if (lineHeight > 0 && currentScrollHeight > wrapThresholdPx(style, lineHeight)) {
        applyGrown(true)
      }
    }

    const measure = (fromResize = false) => {
      if (attachmentCount > 0) {
        applyGrown(true)

        return
      }

      const text = editor.textContent ?? ''

      if (grownRef.current) {
        measureGrown(text, fromResize)
      } else {
        measureSingleRow(text, fromResize)
      }
    }

    const nativeRO = hasNativeResizeObserver()
    let mutationRafId = 0

    const onInput = () => measure(false)
    const onMutation = nativeRO
      ? () => {
          if (mutationRafId !== 0) {
            return
          }

          mutationRafId = requestAnimationFrame(() => {
            mutationRafId = 0
            measure(false)
          })
        }
      : onInput
    const onResize = () => measure(true)

    // In real browsers, ResizeObserver delivers the initial measurement right after
    // Blink's natural layout pass (before paint), avoiding a forced synchronous
    // reflow + getComputedStyle on every chat/tab switch.
    if (attachmentCount > 0 || !nativeRO) {
      measure(true)
    }

    const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(onResize)
    // Programmatic draft writes (a queued edit, a restored draft, clearing) do not always emit an
    // input event; watch the text nodes so the row still collapses.
    const mutations = typeof MutationObserver === 'undefined' ? null : new MutationObserver(onMutation)

    observer?.observe(editor)
    mutations?.observe(editor, { characterData: true, childList: true, subtree: true })
    editor.addEventListener('input', onInput)

    return () => {
      if (mutationRafId !== 0) {
        cancelAnimationFrame(mutationRafId)
      }

      observer?.disconnect()
      mutations?.disconnect()
      editor.removeEventListener('input', onInput)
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
