import type { ReactNode } from 'react'

import { WIDGET_SHELL_CLASS } from '@/components/chat/widget-shell'
import { cn } from '@/lib/utils'
import type { ChatCard } from '@/store/cards'

export function CardShell({ card, children }: { card: ChatCard; children: ReactNode }) {
  return (
    <div className={cn(WIDGET_SHELL_CLASS, 'my-2 grid max-w-lg gap-2.5')} data-card={card.card.type}>
      <div className="grid gap-0.5">
        <p className="font-medium text-(--ui-text-primary)">{card.view.title}</p>
        {card.view.detail ? <p className="text-sm text-(--ui-text-secondary)">“{card.view.detail}”</p> : null}
      </div>
      {children}
    </div>
  )
}
