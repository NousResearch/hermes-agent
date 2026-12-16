/** One bucket of `/api/analytics/requests`: requests counted once, tokens by kind, observed spend
 *  (provider-reported) apart from estimates, and requests with neither. */
export interface RequestWindowBucket {
  cache_read_tokens: number
  cache_write_tokens: number
  estimated_usd: number
  input_tokens: number
  observed_usd: number
  output_tokens: number
  reasoning_tokens: number
  requests: number
  unpriced_requests: number
}

export type RequestWindowKind = 'auxiliary' | 'child' | 'main'

/** One exported request: times, routes and numbers only (no session, message or identity). */
export interface RequestWindowRow {
  api_calls: number
  cache_read_tokens: number
  cache_write_tokens: number
  estimated_usd: null | number
  input_tokens: number
  kind: RequestWindowKind
  model: string
  observed_usd: null | number
  output_tokens: number
  provider: string
  reasoning_tokens: number
  recorded_at: number
  source: string
  task: string
}

export interface RequestWindowResponse {
  attribution?: boolean // the agent's local tool-result attribution opt-in; absent on older backends
  by_kind: Record<RequestWindowKind, RequestWindowBucket>
  end: number
  providers: string[]
  rows: RequestWindowRow[]
  sources: string[]
  start: number
  total: RequestWindowBucket
  unrecorded: { replies: number; sessions: number } // replies whose session recorded no request (pre-ledger)
}
