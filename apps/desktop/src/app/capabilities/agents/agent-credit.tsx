import { Badge } from '@/components/ui/badge'
import { useI18n } from '@/i18n'

import type { AgentRecipe } from './catalog'

interface CreditProps {
  recipe: AgentRecipe
  onTier?: (tier: AgentRecipe['tier']) => void
  selected?: boolean
}

export function AgentCredit({ recipe, onTier, selected }: CreditProps) {
  const { t } = useI18n()
  const label = t.catalog.tierLabels[recipe.tier]
  return (
    <span className="market-credit">
      {recipe.author && <bdi>{recipe.author}</bdi>}
      <Badge asChild={Boolean(onTier)} size="xs" variant={recipe.tier === 'community' ? 'outline' : 'default'}>
        {onTier ? (
          <button aria-pressed={selected} className="market-tier relative z-10" onClick={() => onTier(recipe.tier)} type="button">
            {label}
          </button>
        ) : (
          label
        )}
      </Badge>
    </span>
  )
}
