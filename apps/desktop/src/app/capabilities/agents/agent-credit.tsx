import { useI18n } from '@/i18n'

import { CatalogSourceBadge } from '../catalog/catalog-metadata'

import type { AgentRecipe } from './catalog'

export function AgentCredit({ recipe }: { recipe: AgentRecipe }) {
  const { t } = useI18n()
  return (
    <span className="market-credit">
      {recipe.author && <bdi>{recipe.author}</bdi>}
      <CatalogSourceBadge label={t.catalog.tierLabels[recipe.tier]} source={recipe.tier} />
    </span>
  )
}
