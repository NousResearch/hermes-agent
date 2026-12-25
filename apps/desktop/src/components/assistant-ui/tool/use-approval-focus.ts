import { useStore } from '@nanostores/react'
import { useEffect, useRef } from 'react'

import { yieldComposerFocus } from '@/app/chat/composer/focus'
import { $approvalFocusTarget, cancelApprovalFocus } from '@/store/approval-focus'
import type { ApprovalRequest } from '@/store/prompts'

export function useApprovalFocus(storedSessionId: string | null, requests: ApprovalRequest[]) {
  const target = useStore($approvalFocusTarget)
  const ref = useRef<HTMLElement>(null)
  const requestId =
    target?.storedSessionId === storedSessionId &&
    target.isCurrent() &&
    requests.some(request => request.requestId === target.requestId)
      ? target.requestId
      : undefined

  useEffect(() => {
    if (!requestId || !target) {
      return
    }

    let frame: number
    const focus = () => {
      if ($approvalFocusTarget.get() !== target || !target.isCurrent()) {
        return
      }

      const card = Array.from(
        ref.current?.querySelectorAll<HTMLElement>('[data-slot="tool-approval-card"]') ?? []
      ).find(node => node.dataset.requestId === requestId)

      // The stack may still be promoting this card, or its chat may be behind
      // the route cover/hydration overlay. Never focus an exiting or hidden card.
      if (card && !card.closest('[inert], [aria-hidden="true"]') && card.getClientRects().length) {
        yieldComposerFocus(null)
        card.scrollIntoView({ block: 'nearest', behavior: 'instant' })
        card.focus({ preventScroll: true })
        cancelApprovalFocus()

        return
      }

      frame = requestAnimationFrame(focus)
    }
    frame = requestAnimationFrame(focus)

    return () => cancelAnimationFrame(frame)
  }, [requestId, target])

  return { ref, requestId }
}
