// -- Webhooks (subscription CRUD) --------------------------------------------
// Incoming HTTP event routes served by the webhook gateway platform. Backed by
// the same JSON store the CLI/dashboard use; per-route HMAC secrets are
// redacted on read and surfaced exactly once on create.

export interface WebhookRoute {
  created_at: null | string
  /** Stable id of the routine each event runs (in this route's profile); null = a new agent run. Absent
   *  on backends from before the field existed. */
  cron_job?: null | string
  deliver: string
  deliver_only: boolean
  description: string
  enabled: boolean
  events: string[]
  name: string
  prompt: string
  secret_set: boolean
  signature: null | WebhookSignature
  skills: string[]
  url: string
}

export type WebhookSignature = 'generic' | 'github' | 'gitlab' | 'linear'

export interface WebhooksResponse {
  base_url: string
  /** True when this backend binds a route to a routine (`cron_job`). Absent on older backends, which
   *  drop the field and save a plain agent route. */
  cron_job_routes?: boolean
  enabled: boolean
  subscriptions: WebhookRoute[]
}

export interface WebhookCreatePayload {
  /** Run this existing routine (by id, in the request's profile) on each event instead of a new agent run. */
  cron_job?: string
  deliver?: string
  deliver_chat_id?: string
  deliver_only?: boolean
  description?: string
  events?: string[]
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
