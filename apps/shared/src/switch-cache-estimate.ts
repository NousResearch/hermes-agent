/** Pre-pick prompt-cache estimate for a model picker: what switching away from the current model
 *  makes the next reply re-read uncached. A pure read of what the client already holds (the owner's
 *  `session.usage` and the picker catalog's per-model rates): it sends nothing. */

/** No provider caches a prefix below this (Anthropic / OpenAI / Qwen documented minimum). */
export const MIN_CACHEABLE_PREFIX_TOKENS = 1024

/** The `session.usage` fields the estimate trusts. */
export interface SwitchEvidence {
  context_estimated?: boolean | null
  context_source?: null | string
  context_used?: null | number
  model?: null | string
}

/** The prompt the provider measured on the CURRENT model, else null: an estimated size (a compaction
 *  rewrote the transcript), a measurement taken on another model (a route change since, until a reply
 *  measures again), or a prefix too small to be cached. */
export function measuredSwitchPrefix(usage: null | SwitchEvidence | undefined, currentModel: string): null | number {
  if (!usage || !currentModel || usage.model !== currentModel) {
    return null
  }

  if (usage.context_estimated || (usage.context_source && usage.context_source !== 'provider_usage')) {
    return null
  }

  const tokens = Math.floor(Number(usage.context_used) || 0)

  return tokens >= MIN_CACHEABLE_PREFIX_TOKENS ? tokens : null
}

/** A catalog `$/Mtok` string (`"$3.00"`, `"free"`) as a number; null when unknown (`""`). */
export function perMillion(price: null | string | undefined, free = false): null | number {
  if (free) {
    return 0
  }

  const match = typeof price === 'string' ? /\d+(?:\.\d+)?/.exec(price.replaceAll(',', '')) : null

  return match ? Number(match[0]) : null
}

/** The re-read priced at the target's listed input rate; null when the target lists none. */
export function switchRewriteUsd(tokens: number, inputPrice: null | string | undefined, free = false): null | number {
  const rate = perMillion(inputPrice, free)

  return rate === null ? null : (rate * tokens) / 1_000_000
}

/** `~$0.15`, sub-cent `~$0.0123`, `$0.00` for free; `''` when unpriced (dollars omitted). */
export function formatSwitchUsd(usd: null | number): string {
  if (usd === null || !Number.isFinite(usd)) {
    return ''
  }

  if (usd === 0) {
    return '$0.00'
  }

  return usd < 0.01 ? `~$${Math.max(usd, 0.0001).toFixed(4)}` : `~$${usd.toFixed(2)}`
}
