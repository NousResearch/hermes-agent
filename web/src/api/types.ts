/**
 * Canonical TypeScript DTOs mirroring `hermes-core`, `hermes-gateway`, and
 * `hermes-storage` wire formats.
 */

export const JSONRPC_VERSION = "2.0" as const;
export const EXPECTED_PROTOCOL_VERSION = "hermes-gateway-v1" as const;

export type ConnectionState = "disconnected" | "connecting" | "connected" | "error";

export type Role = "system" | "user" | "assistant" | "tool";

export type ApprovalChoice = "approve_once" | "approve_session" | "deny";

export type RiskTier = "low" | "medium" | "high" | "critical";

export interface HealthResponse {
  status: string;
  protocol: string;
  version: string;
}

export interface HealthCheckResult {
  health: HealthResponse;
  latencyMs: number;
}

export interface TokenUsage {
  input_tokens: number;
  output_tokens: number;
  cache_read_tokens?: number;
  cache_write_tokens?: number;
  reasoning_tokens?: number;
}

export interface ToolCall {
  id: string;
  name: string;
  arguments: unknown;
}

export interface Message {
  role: Role;
  content: string;
  reasoning?: string | null;
  tool_calls?: ToolCall[];
  tool_call_id?: string | null;
  name?: string | null;
  created_at: string;
}

export interface SessionMetadata {
  id: string;
  title: string;
  platform: string;
  provider: string;
  model: string;
  cwd: string;
  parent_session_id?: string | null;
  usage: TokenUsage;
  message_count: number;
  created_at: string;
  updated_at: string;
}

export interface CronJobRecord {
  id: string;
  name: string;
  schedule: string;
  prompt: string;
  platform: string;
  target?: string | null;
  enabled: boolean;
  next_run_at?: string | null;
  last_run_at?: string | null;
  last_status?: string | null;
  created_at: string;
}

export interface ToolDescriptor {
  name: string;
  toolset: string;
  description: string;
  risk: RiskTier;
  requiresApproval: boolean;
  enabled: boolean;
}

export interface SkillDescriptor {
  name: string;
  category: string;
  description: string;
  triggers: string[];
  installed: boolean;
}

export interface MemoryEntry {
  id: string;
  scope: "user" | "session" | "project";
  key: string;
  summary: string;
  updatedAt: string;
}

export type KanbanColumn = "backlog" | "in_progress" | "review" | "done";

export interface KanbanCardItem {
  id: string;
  title: string;
  column: KanbanColumn;
  owner: string;
  priority: "low" | "medium" | "high";
  sessionId?: string;
}

export interface RpcRequest {
  jsonrpc: "2.0";
  id: number | string;
  method: string;
  params: Record<string, unknown>;
}

export interface RpcErrorObject {
  code: number;
  message: string;
  data?: unknown;
}

export interface RpcResponse<TResult = unknown> {
  jsonrpc: "2.0";
  id: number | string | null;
  protocol?: string;
  result?: TResult;
  error?: RpcErrorObject;
}

export interface RpcNotification {
  jsonrpc: "2.0";
  method: string;
  params: Record<string, unknown>;
}

export interface AuthResult {
  authenticated: boolean;
}

export interface TurnSendResult {
  session_id: string;
  response: string;
  usage: TokenUsage;
}

export interface TurnSteerResult {
  session_id: string;
  queued: boolean;
}

export interface TurnCancelResult {
  session_id: string;
  cancelled: boolean;
}

export interface ApprovalRespondResult {
  approval_id: string;
  accepted: boolean;
}

export interface OpenAiChatMessage {
  role: string;
  content: string | null;
  name?: string;
  tool_call_id?: string;
}

export interface OpenAiChatRequest {
  model: string;
  messages: OpenAiChatMessage[];
  temperature?: number;
  top_p?: number;
  max_tokens?: number;
  stream?: boolean;
  stop?: string[];
}

export interface OpenAiUsage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
}

export interface OpenAiChoice {
  index: number;
  message: OpenAiChatMessage;
  finish_reason?: string | null;
}

export interface OpenAiChatResponse {
  id: string;
  object: string;
  created: number;
  model: string;
  choices: OpenAiChoice[];
  usage?: OpenAiUsage | null;
}

export interface OpenAiModelEntry {
  id: string;
  object: string;
  created: number;
  owned_by: string;
}

export interface OpenAiModelList {
  object: string;
  data: OpenAiModelEntry[];
}

export type AgentEvent =
  | { type: "turn_started"; session_id: string; turn: number }
  | { type: "text_delta"; delta: string }
  | { type: "reasoning_delta"; delta: string }
  | { type: "tool_started"; call_id: string; name: string; summary: string }
  | {
      type: "tool_completed";
      call_id: string;
      name: string;
      ok: boolean;
      duration_ms: number;
      preview: string;
    }
  | { type: "context_compressed"; before_messages: number; after_messages: number }
  | { type: "subagent_updated"; child_id: string; label: string; state: string }
  | { type: "turn_completed"; session_id: string; final_response: string; usage: TokenUsage }
  | { type: "status"; level: string; message: string }
  | {
      type: "approval_requested";
      call_id: string;
      tool: string;
      command_preview: string;
      risk: string;
      reason: string;
    }
  | { type: "session_switched"; session_id: string; title: string; usage: TokenUsage }
  | { type: "turn_failed"; session_id: string; error: string };

export interface GatewayEventNotification {
  sessionId: string;
  event: AgentEvent;
}

export interface LiveToolRun {
  callId: string;
  name: string;
  summary: string;
  status: "running" | "succeeded" | "failed";
  durationMs?: number;
  preview?: string;
}

export interface PendingApproval {
  callId: string;
  sessionId: string;
  tool: string;
  commandPreview: string;
  risk: RiskTier;
  reason: string;
}

export interface SubagentStatus {
  childId: string;
  label: string;
  state: string;
}
