import '@/components/ui/connector-card.css'

import type { ReactNode } from 'react'

import { WIDGET_SHELL_CLASS } from '@/components/chat/widget-shell'
import { ConnectorLogo } from '@/components/ui/connector-logo'
import { connectorSubject } from '@/lib/connector-tools'
import { cn } from '@/lib/utils'
import type { ChatCard } from '@/store/cards'

interface CardShellProps {
  /** A badge at the end of the title row. */
  aside?: ReactNode
  card: ChatCard
  children: ReactNode
  /** The app the card is about. A card type this app does not know names none. */
  connector?: string
  /** The agent's words, always quoted. */
  detail?: null | string
  /** Who asks, after the title. */
  meta?: string
}

export function CardShell({ aside, card, children, connector, detail, meta }: CardShellProps) {
  return (
    <div className={cn(WIDGET_SHELL_CLASS, 'chat-card my-2 flex max-w-lg gap-2.5')} data-card={card.card.type}>
      {connector ? (
        <ConnectorLogo
          className="size-6 shrink-0 rounded-md text-[0.6875rem]"
          connector={connectorSubject(connector)}
        />
      ) : null}
      <div className="grid min-w-0 flex-1 gap-2">
        <div className="flex min-h-6 flex-wrap items-center gap-x-2 gap-y-1">
          <p className="min-w-0 text-[length:var(--conversation-text-font-size)] font-medium text-(--ui-text-primary)">
            {card.view.title}
          </p>
          {meta ? <span className="min-w-0 truncate text-xs text-(--ui-text-tertiary)">{meta}</span> : null}
          {aside ? <span className="ms-auto flex shrink-0">{aside}</span> : null}
        </div>
        {detail ? <p className="text-sm break-words text-(--ui-text-secondary)">“{detail}”</p> : null}
        {children}
      </div>
    </div>
  )
}
