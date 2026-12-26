// Dashboard webhook subscription CRUD (/api/webhooks); re-exported from ./api.

export interface WebhookRoute {
  name: string;
  description: string;
  events: string[];
  deliver: string;
  deliver_only: boolean;
  prompt: string;
  skills: string[];
  created_at: string | null;
  url: string;
  secret_set: boolean;
  enabled: boolean;
  signature: WebhookSignature | null;
  signature_header?: string;
  signature_encoding?: "hex" | "base64";
  signature_prefix?: string;
  event_type_header?: string;
  event_type_path?: string;
}

export type WebhookSignature = "generic" | "github" | "gitlab" | "linear" | "hmac-sha256";

export interface WebhooksResponse {
  enabled: boolean;
  base_url: string;
  subscriptions: WebhookRoute[];
}

export interface WebhookEnableResponse {
  ok: boolean;
  platform: "webhook";
  enabled: true;
  needs_restart: boolean;
  restart_started?: boolean;
  restart_action?: string;
  restart_pid?: number | null;
  restart_error?: string;
}

export interface WebhookCreate {
  name: string;
  description?: string;
  events?: string[];
  prompt?: string;
  skills?: string[];
  deliver?: string;
  deliver_only?: boolean;
  deliver_chat_id?: string;
  signature?: WebhookSignature;
  signature_header?: string;
  signature_encoding?: "hex" | "base64";
  signature_prefix?: string;
  event_type_header?: string;
  event_type_path?: string;
}
