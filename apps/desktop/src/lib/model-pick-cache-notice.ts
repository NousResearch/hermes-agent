import { translateNow } from '@/i18n/runtime'

/** The owner's estimate on an applied model pick (`session.mutate` operation=model). */
export interface PrefixAtRisk {
  tokens: number
  rewrite_usd: null | string
}

function readPrefixAtRisk(result: unknown): null | PrefixAtRisk {
  const value = (result as { prefix_at_risk?: unknown } | undefined)?.prefix_at_risk as
    | Partial<PrefixAtRisk>
    | undefined

  return value && typeof value.tokens === 'number' && value.tokens > 0
    ? { tokens: value.tokens, rewrite_usd: typeof value.rewrite_usd === 'string' ? value.rewrite_usd : null }
    : null
}

function costLabel(usd: null | string): string {
  const amount = usd === null ? Number.NaN : Number(usd)

  if (!Number.isFinite(amount)) {
    return ''
  }

  return amount > 0 && amount < 0.01 ? `~$${amount.toFixed(4)}` : `~$${amount.toFixed(2)}`
}

/** The toast text for an applied pick's estimate, or null when the owner sent none (same route,
 * unmeasured or just-compacted session, older backend). An unpriced target shows tokens only. */
export function prefixAtRiskMessage(result: unknown, model: string): null | string {
  const estimate = readPrefixAtRisk(result)

  return estimate
    ? translateNow(
        'shell.modelMenu.pickRereads',
        model,
        estimate.tokens.toLocaleString(),
        costLabel(estimate.rewrite_usd)
      )
    : null
}
