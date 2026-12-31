import { type RefObject, useLayoutEffect, useState } from 'react'

import { Kbd } from '@/components/ui/kbd'
import { useI18n } from '@/i18n'

import type { PromptSuggestion } from './hooks/use-prompt-suggestion'

interface PromptSuggestionHintProps {
  editorRef: RefObject<HTMLDivElement | null>
  suggestion: PromptSuggestion
}

interface HintPlacement {
  /** Just past the ghost text on its line, or null to sit at the line's end (no measurer, RTL). */
  left: null | number
  lineHeight: number
  top: number
}

let measureContext: null | OffscreenCanvasRenderingContext2D = null

/** The ghost is the editor's own ::before, so the hint is placed by measuring that line once per
 *  suggestion; CSS clamps it inside the field as the composer resizes. */
function placeHint(editor: HTMLDivElement, text: string): HintPlacement {
  const style = getComputedStyle(editor)
  const fontSize = Number.parseFloat(style.fontSize) || 14
  const lineHeight = Number.parseFloat(style.lineHeight) || fontSize * 1.5
  const top = editor.offsetTop + (Number.parseFloat(style.paddingTop) || 0)

  if (style.direction === 'rtl' || typeof OffscreenCanvas === 'undefined') {
    return { left: null, lineHeight, top }
  }

  measureContext ??= new OffscreenCanvas(1, 1).getContext('2d')

  if (!measureContext) {
    return { left: null, lineHeight, top }
  }

  measureContext.font = style.font
  measureContext.letterSpacing = style.letterSpacing
  const start = editor.offsetLeft + (Number.parseFloat(style.paddingLeft) || 0)

  return { left: start + measureContext.measureText(text).width, lineHeight, top }
}

/** The key hint (and inline suffix while match-as-you-type is active) for a painted next-prompt suggestion. */
export function PromptSuggestionHint({ editorRef, suggestion }: PromptSuggestionHintProps) {
  const { t } = useI18n()
  const { accept, draft, text } = suggestion
  const [placement, setPlacement] = useState<HintPlacement | null>(null)
  const measuredText = draft ? draft : (text ?? '')

  useLayoutEffect(() => {
    const editor = editorRef.current

    if (!editor || !text) {
      setPlacement(null)
      return
    }

    const measure = () => setPlacement(placeHint(editor, measuredText))

    measure()

    if (typeof ResizeObserver === 'undefined') {
      return
    }

    const observer = new ResizeObserver(measure)

    observer.observe(editor)

    return () => observer.disconnect()
  }, [editorRef, measuredText, text])

  if (!text) {
    return null
  }

  const left = placement?.left

  if (draft) {
    return (
      <span
        className="pointer-events-none absolute flex items-center overflow-hidden whitespace-pre text-muted-foreground/60"
        data-slot="composer-prompt-suggestion-inline"
        style={{
          height: placement?.lineHeight,
          left: left == null ? undefined : `${left}px`,
          maxWidth: left == null ? '100%' : `calc(100% - ${left}px)`,
          top: placement?.top ?? 0
        }}
      >
        <span className="truncate">{text}</span>
        <button
          aria-label={t.composer.useSuggestion}
          className="pointer-events-auto flex shrink-0 cursor-pointer items-center bg-transparent p-0 ps-1.5 text-muted-foreground"
          data-slot="composer-prompt-suggestion-hint"
          onClick={accept}
          onMouseDown={event => event.preventDefault()}
          tabIndex={-1}
          type="button"
        >
          <Kbd size="sm" variant="ghost">
            Tab
          </Kbd>
        </button>
      </span>
    )
  }

  return (
    <button
      aria-label={t.composer.useSuggestion}
      className="absolute flex cursor-pointer items-center bg-transparent p-0 ps-1.5 text-muted-foreground"
      data-slot="composer-prompt-suggestion-hint"
      onClick={accept}
      // Keep the caret in the editor: the accept refocuses it at the end of the filled draft.
      onMouseDown={event => event.preventDefault()}
      style={{
        height: placement?.lineHeight,
        insetInlineEnd: left == null ? 0 : undefined,
        left: left == null ? undefined : `min(${left}px, calc(100% - 2.5rem))`,
        top: placement?.top ?? 0
      }}
      tabIndex={-1}
      type="button"
    >
      <Kbd size="sm" variant="ghost">
        Tab
      </Kbd>
    </button>
  )
}
