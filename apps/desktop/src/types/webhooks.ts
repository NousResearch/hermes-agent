// -- Webhooks (subscription CRUD) --------------------------------------------
// Incoming HTTP event routes served by the webhook gateway platform. Backed by
// the same JSON store the CLI/dashboard use; per-route HMAC secrets are
// redacted on read and surfaced exactly once on create.

export interface WebhookRoute {
  created_at: null | string
  deliver: string
  deliver_only: boolean
  description: string
  enabled: boolean
  events: string[]
  // Count only: the list never carries filter operands.
  filter_count?: number
  name: string
  prompt: string
  secret_set: boolean
  signature: null | WebhookSignature
  skills: string[]
  url: string
}

// Declarative route filter leaf (gateway/platforms/webhook_filters.py); the
// gateway also accepts all/any/not groups, which the form does not build.
export type WebhookFilterOp = 'contains' | 'equals' | 'exists' | 'missing' | 'not_equals' | 'regex'

export type WebhookFilterSpec = { field: string } & Partial<Record<WebhookFilterOp, unknown>>

export type WebhookFilterReason =
  | 'field_present'
  | 'group_failed'
  | 'invalid'
  | 'matched'
  | 'missing_field'
  | 'not_previewable'
  | 'value_mismatch'

// Preview never echoes sample values: field paths and reason codes only.
export interface WebhookFilterPreviewResponse {
  matched: boolean
  results: { field: null | string; matched: boolean; op: null | string; reason: WebhookFilterReason }[]
}

export interface WebhookFilterPreviewPayload {
  event_type?: string
  filters: WebhookFilterSpec[]
  sample: Record<string, unknown>
}

export type WebhookSignature = 'generic' | 'github' | 'gitlab' | 'linear'

export interface WebhooksResponse {
  base_url: string
  enabled: boolean
  subscriptions: WebhookRoute[]
}

export interface WebhookCreatePayload {
  deliver?: string
  deliver_chat_id?: string
  deliver_only?: boolean
  description?: string
  events?: string[]
  filters?: WebhookFilterSpec[]
  name: string
  prompt?: string
  signature?: WebhookSignature
  skills?: string[]
}

// Create echoes the route summary plus the one-time secret.
export interface WebhookCreateResponse extends WebhookRoute {
  secret: string
}

export interface WebhookEnableResponse {
  enabled: true
  needs_restart: boolean
  ok: boolean
  platform: 'webhook'
  restart_action?: string
  restart_error?: string
  restart_pid?: null | number
  restart_started?: boolean
}
