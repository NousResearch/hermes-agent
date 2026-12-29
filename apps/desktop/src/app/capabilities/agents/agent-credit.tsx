import { useI18n } from '@/i18n'

import { CatalogSourceBadge } from '../catalog/catalog-metadata'

import type { AgentRecipe } from './catalog'

interface CreditProps {
  recipe: AgentRecipe
  onTier?: (tier: AgentRecipe['tier']) => void
  selected?: boolean
}

export function AgentCredit({ recipe, onTier, selected }: CreditProps) {
  const { t } = useI18n()
  return (
    <span className="market-credit">
      {recipe.author && <bdi>{recipe.author}</bdi>}
      <CatalogSourceBadge
        label={t.catalog.tierLabels[recipe.tier]}
        onSource={onTier && (() => onTier(recipe.tier))}
        selected={selected}
        source={recipe.tier}
      />
    </span>
  )
}
