/** Persisted input is the uncached bucket. Cache reads/writes are disjoint input;
 * reasoning is already included in output and must never be added a second time. */
export interface TokenBuckets {
  input_tokens?: number | null
  output_tokens?: number | null
  cache_read_tokens?: number | null
  cache_write_tokens?: number | null
}

export function cachedInputTokens(usage: TokenBuckets): number {
  return (usage.cache_read_tokens ?? 0) + (usage.cache_write_tokens ?? 0)
}

export function promptTokens(usage: TokenBuckets): number {
  return (usage.input_tokens ?? 0) + cachedInputTokens(usage)
}

export function totalTokens(usage: TokenBuckets): number {
  return promptTokens(usage) + (usage.output_tokens ?? 0)
}
