import { type KeyboardEvent, type ReactNode, useState } from 'react'

import { Dialog } from '@/components/ui/dialog'
import { isImeComposing } from '@/lib/ime'
import { cn } from '@/lib/utils'

interface PageQuestionProps {
  children?: ReactNode
  /** Hide the page behind it instead of dimming it. */
  covers?: boolean
  onCancel: () => void
  slot: string
  /** Another question comes first; this one keeps what was typed into it. */
  waits?: boolean
}

/** One question can follow another, and a page picks the moment it asks. */
const SETTLE_MS = 500

/** False while the question has only just come up, maybe under a click meant for what was there before. */
export function useSettled(): () => boolean {
  const [shownAt] = useState(() => performance.now())

  return () => performance.now() - shownAt >= SETTLE_MS
}

/**
 * A question about one Browser tab's page. It covers the page, not the app, so
 * the chat, the tab strip and the address bar stay usable while it waits. It is
 * app UI: the agent's tools act inside the `<webview>` and cannot see or press it.
 *
 * It wears the dialog's look but is not one: a Radix layer takes Escape from the
 * whole window, and the app reads any `role="dialog"` as covering the chat, which
 * would switch off Escape-to-stop there. Here Escape belongs to the question.
 */
export function PageQuestion({ children, covers, onCancel, slot, waits }: PageQuestionProps) {
  const onKeyDown = (event: KeyboardEvent) => {
    // Typing here is not a shortcut for the pane or the chat.
    event.stopPropagation()

    if (event.key === 'Escape' && !isImeComposing(event)) {
      event.preventDefault()
      onCancel()
    }
  }

  return (
    <div
      className={cn('absolute inset-0 z-20 [contain:layout]', covers ? 'bg-background' : 'bg-black/22')}
      data-slot={slot}
      hidden={waits}
    >
      {children && (
        <Dialog open>
          <div
            className="fixed left-1/2 top-1/2 z-(--z-modal) flex max-h-[calc(100%-2rem)] w-[calc(100%-2rem)] max-w-sm -translate-x-1/2 -translate-y-1/2 flex-col rounded-xl border border-(--stroke-nous) bg-(--ui-chat-bubble-background) text-[length:var(--conversation-text-font-size)] text-foreground shadow-nous"
            data-slot="dialog-content"
            onKeyDown={onKeyDown}
            tabIndex={-1}
          >
            <div
              className="grid min-h-0 overflow-y-auto rounded-[inherit] p-[var(--dialog-body-padding,1rem)]"
              data-dialog-body=""
            >
              {children}
            </div>
          </div>
        </Dialog>
      )}
    </div>
  )
}

/** Take the keyboard only from this pane (its address bar, its page) or from
 *  nothing: a page the agent opened must not catch what is typed in the chat. */
export function focusOnOpen(form: HTMLFormElement | null) {
  const active = document.activeElement

  if (form && (!active || active === document.body || form.closest('aside')?.contains(active))) {
    form.querySelector<HTMLElement>('input, button')?.focus()
  }
}
