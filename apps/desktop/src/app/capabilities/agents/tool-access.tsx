import { useI18n } from '@/i18n'
import { Monitor } from '@/lib/icons'

import { catalogLabel } from '../catalog/catalog-data'

import { useAppPackCopy } from './app-pack-copy'
import type { AgentRecipe } from './catalog'
import { useMarketCopy } from './market-copy'
import { SectionCard } from './section-card'

const ELEVATED_TOOLS = new Set(['terminal', 'file', 'code_execution', 'browser', 'computer_use'])

function Tools({ tools }: { tools: readonly string[] }) {
  const copy = useMarketCopy()
  const labels: Record<string, string> = copy.tools
  return (
    <>
      <ul className="market-chips">
        {tools.map(key => (
          <li key={key}>
            <span className="market-chip" data-elevated={ELEVATED_TOOLS.has(key) || undefined}>
              {ELEVATED_TOOLS.has(key) && <Monitor aria-hidden />}
              {Object.hasOwn(labels, key) ? labels[key] : catalogLabel(key)}
            </span>
          </li>
        ))}
      </ul>
      {tools.some(key => ELEVATED_TOOLS.has(key)) && (
        <p className="market-legend">
          <Monitor aria-hidden />
          {copy.access}
        </p>
      )}
    </>
  )
}

interface ToolAccessProps {
  recipe: AgentRecipe
  installed: boolean
  loading: boolean
  /** The toolsets an added copy really has. Its owner's settings decide that, not the author's list. */
  granted?: readonly string[]
}

export function ToolAccess({ recipe, installed, loading, granted }: ToolAccessProps) {
  const copy = useMarketCopy()
  const pack = useAppPackCopy()
  const { t } = useI18n()
  const allowed = installed ? granted : undefined
  // A removed agent, or one in a newer format, has no readable listing to count.
  const listed = !recipe.unlisted && !recipe.newerFormat
  return (
    <SectionCard
      info={copy.about.tools}
      title={copy.toolAccess}
      value={
        <>
          {listed && <span>{copy.listed(recipe.tools.length)}</span>}
          <span>{allowed ? copy.allowed(allowed.length) : copy.accessUnknown}</span>
        </>
      }
    >
      <h4>{copy.allowedHere}</h4>
      {allowed ? (
        <Tools tools={allowed} />
      ) : (
        <p>{!installed ? copy.allowedLater : loading ? t.common.loading : pack.unknown}</p>
      )}
      {listed && (
        <>
          <h4>
            {copy.listedHere} · {recipe.tools.length}
          </h4>
          {recipe.tools.length ? <Tools tools={recipe.tools} /> : <p>{copy.noTools}</p>}
          <p>{copy.listedNote}</p>
        </>
      )}
    </SectionCard>
  )
}
