/**
 * The floating "Quote" action for text selection.
 *
 * When the user selects PART of an assistant reply (the whole selection must
 * live inside ONE assistant message), a small button appears just above the
 * selection; pressing it pushes that fragment onto the quote stack — the
 * composer tray — and clears the selection. A collapsed caret, a selection in
 * the composer, or a cross-message selection shows nothing.
 *
 * Each chat surface mounts one of these, scoped through `scopeRef`, so tiled
 * surfaces never double the button on the same selection.
 */
import { type RefObject, useEffect, useState } from 'react'
import { createPortal } from 'react-dom'

import { useI18n } from '@/i18n'
import { QuoteIcon } from '@/lib/icons'

import { addQuote, selectionQuoteText } from './quote-stack'

const ASSISTANT_MESSAGE_SELECTOR = '[data-slot="aui_assistant-message-root"]'

interface FloatingQuote {
  messageId: string
  text: string
  /** Viewport coords of the selection's midpoint-top; the button floats above. */
  x: number
  y: number
}

/** Walks up from `node` to the assistant message element owning it, or null.
 * `MessagePrimitive.Root` renders `data-message-id` on that element. */
function assistantMessageElement(node: null | Node): HTMLElement | null {
  let element = node instanceof HTMLElement ? node : node?.parentElement ?? null

  while (element) {
    if (element.matches(ASSISTANT_MESSAGE_SELECTOR)) {
      return element
    }
    element = element.parentElement
  }

  return null
}

export function SelectionQuoteAction({ scopeRef }: { scopeRef: RefObject<null | HTMLElement> }) {
  const { t } = useI18n()
  const [floating, setFloating] = useState<FloatingQuote | null>(null)

  useEffect(() => {
    const update = (): void => {
      const selection = document.getSelection()

      if (!selection || selection.isCollapsed || selection.rangeCount === 0) {
        setFloating(null)
        return
      }

      // Scope to this chat surface: only the surface owning the selected
      // message shows the button.
      if (!scopeRef.current?.contains(selection.anchorNode)) {
        setFloating(null)
        return
      }

      const anchorMessage = assistantMessageElement(selection.anchorNode)
      const focusMessage = assistantMessageElement(selection.focusNode)

      if (!anchorMessage || anchorMessage !== focusMessage) {
        setFloating(null)
        return
      }

      const messageId = anchorMessage.getAttribute('data-message-id')
      const text = selectionQuoteText(() => selection)

      if (!messageId || !text) {
        setFloating(null)
        return
      }

      const rect = selection.getRangeAt(0).getBoundingClientRect()
      setFloating({ messageId, text, x: rect.left + rect.width / 2, y: rect.top })
    }

    const onSelectionChange = (): void => update()
    // The button is positioned against the selection's viewport rect; a scroll
    // would leave it floating over unrelated text.
    const onScroll = (): void => setFloating(null)
    const onKeyDown = (event: KeyboardEvent): void => {
      if (event.key === 'Escape') {
        setFloating(null)
      }
    }

    document.addEventListener('selectionchange', onSelectionChange)
    document.addEventListener('scroll', onScroll, true)
    document.addEventListener('keydown', onKeyDown)

    return () => {
      document.removeEventListener('selectionchange', onSelectionChange)
      document.removeEventListener('scroll', onScroll, true)
      document.removeEventListener('keydown', onKeyDown)
    }
  }, [scopeRef])

  const quote = (): void => {
    if (!floating) {
      return
    }

    addQuote(floating.messageId, floating.text)
    window.getSelection()?.removeAllRanges()
    setFloating(null)
  }

  if (!floating) {
    return null
  }

  return createPortal(
    <button
      className="fixed z-50 flex -translate-x-1/2 -translate-y-full items-center gap-1 rounded-md border border-(--ui-stroke-secondary) bg-(--ui-bg-secondary) px-2 py-1 text-xs text-(--ui-text-primary) shadow-md hover:bg-(--ui-control-hover-background)"
      onClick={quote}
      // Keep the selection alive: a plain mousedown would collapse it (and
      // selectionchange would unmount the button) before the click lands.
      onMouseDown={event => event.preventDefault()}
      style={{ left: floating.x, top: floating.y - 6 }}
      type="button"
    >
      <QuoteIcon className="size-3.5" />
      {t.assistant.thread.quote}
    </button>,
    document.body
  )
}