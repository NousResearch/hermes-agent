/** Settings ▸ Usage ▸ Custom: one local-time window read from the request ledger. */
export interface SpendWindowCopy {
  custom: string
  from: string
  to: string
  provider: string
  source: string
  allProviders: string
  allSources: string
  export: string
  exported: string
  loading: string
  retry: string
  empty: string
  invalidRange: string
  unsupported: string
  kind: string
  requests: string
  input: string
  cacheRead: string
  cacheWrite: string
  output: string
  observed: string
  estimated: string
  kinds: { main: string; child: string; auxiliary: string; total: string }
  observedHint: string
  unrecorded: (replies: number, chats: number) => string
  attributionOff: string
  unpriced: (requests: number) => string
  partial: (message: string) => string
}
