import type { CardAction } from '@hermes/shared'

import { Button } from '@/components/ui/button'
import { answerCard, type ChatCard } from '@/store/cards'

const VARIANTS = { decline: 'ghost', primary: 'default', secondary: 'secondary' } as const

interface CardActionsProps {
  /** Whether an action still misses something the person has to fill in. */
  blocked?: (action: CardAction) => boolean
  card: ChatCard
  /** What a press sends. A decline never sends the form with it. */
  onPress?: (action: CardAction) => void
}

export function CardActions({
  blocked = () => false,
  card,
  onPress = action => void answerCard(card, action.id)
}: CardActionsProps) {
  const waiting = card.requestId === null

  return (
    <div className="flex flex-wrap gap-2">
      {card.view.actions?.map(action => {
        const declines = action.role === 'decline'

        return (
          <Button
            disabled={waiting || (!declines && blocked(action))}
            key={action.id}
            loading={waiting && !declines && card.pressed.includes(action.id)}
            onClick={() => (declines ? answerCard(card, action.id) : onPress(action))}
            size="sm"
            variant={VARIANTS[action.role]}
          >
            {action.label}
          </Button>
        )
      })}
    </div>
  )
}
