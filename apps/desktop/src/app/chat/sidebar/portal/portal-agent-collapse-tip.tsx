import type { ReactNode } from 'react'
import { useId } from 'react'

import { Tip } from '@/components/ui/tooltip'

interface SearchHeldTipProps {
  children: (reasonId: string | undefined) => ReactNode
  held: boolean
  label: string
  reason: string
}

/** The agent card's disclosure tip. While a search holds the card open the arrow stays disabled, and
 *  a disabled button fires no pointer or focus events, so the reason ("Clear search to collapse
 *  chats") is the tip of a focusable wrapper around it and the arrow's description for screen
 *  readers (#168313). The tree is the same held or not: remounting the arrow would drop its caret
 *  flip (useCaretFlip only re-applies on an open change). */
export function SearchHeldTip({ children, held, label, reason }: SearchHeldTipProps) {
  const reasonId = useId()

  return (
    <Tip disabled={!held} label={reason}>
      {/* While held this is the arrow's Tab stop, so it names itself after the arrow and carries the
          reason; out of a search it is a plain box and the arrow is the stop. */}
      <span
        aria-describedby={held ? reasonId : undefined}
        aria-label={held ? label : undefined}
        className="portal-agent-collapse-hold"
        role={held ? 'group' : undefined}
        tabIndex={held ? 0 : undefined}
      >
        <Tip disabled={held} label={label}>
          {children(held ? reasonId : undefined)}
        </Tip>
        {held && (
          <span className="sr-only" id={reasonId}>
            {reason}
          </span>
        )}
      </span>
    </Tip>
  )
}
