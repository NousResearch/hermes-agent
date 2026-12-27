/** Types for the missions view (C6 gateway `/api/missions*` read model). */

export interface MissionInFlight {
  role?: string | null
  cycle?: number | null
  directive?: number | null
  attempt?: number | null
}

export interface MissionRow {
  id: string
  name: string
  title: string | null
  kind: string
  state: string
  cycle: number | null
  last_verdict: string | null
  age_seconds: number | null
  flags: string[]
  profile: string | null
  evaluator_profile: string | null
  executor_session: string | null
  evaluator_sessions: string[]
  in_flight: MissionInFlight | null
  pending_eval: string | null
  last_directive: string | null
  started_at: string | null
  updated_at: string | null
  last_activity: string | null
}

export interface MissionsListResponse {
  missions: MissionRow[]
}

export interface MissionDirective {
  number: number
  filename: string
  title: string
  verdict: string | null
  cycle: number | null
}

export interface MissionLogEntry {
  timestamp: string
  action: string
  subject: string
}

export interface MissionSupervisorEvent {
  timestamp: string
  event: string
  detail: string
}

export interface MissionInboxEntry {
  timestamp: string
  role: string | null
  text: string
}

export interface MissionDetail extends MissionRow {
  goal_title: string | null
  goal_excerpt: string | null
  state_json: Record<string, unknown>
  timeline: {
    directives: MissionDirective[]
    log_entries: MissionLogEntry[]
    supervisor_events: MissionSupervisorEvent[]
  }
  supervisor_log_tail: string[]
  inbox: MissionInboxEntry[]
  escalation: { present: boolean; text: string | null }
  sessions: { executor: string | null; evaluator: string[] }
  pause_token?: string | null
}

/** One mission-scoped session row (GET /api/missions/{id}/sessions). */
export interface MissionSession {
  session_id: string
  role: string
  profile: string
  found: boolean
  title: string | null
  title_source: string | null
  source: string | null
  archived: boolean | null
  auto_archived: boolean | null
  created_at: string | null
  ended_at: string | null
  message_count: number | null
}

export interface MissionSessionsResponse {
  mission_id: string
  sessions: MissionSession[]
}

export interface MissionTranscriptMessage {
  role: string | null
  content: unknown
}

export interface MissionTranscriptResponse {
  mission_id: string
  session_id: string
  role: string
  profile: string
  found: boolean
  messages: MissionTranscriptMessage[]
  count: number
}

export interface MissionInboxResponse {
  ok: boolean
  entry: MissionInboxEntry
}

export interface MissionEscalationResponse {
  ok: boolean
  decision: string
  entry: MissionInboxEntry
  pause_released: boolean
  paused: boolean
}

export interface MissionControlResponse {
  ok: boolean
  paused?: boolean
  token?: string
  resumed?: boolean
  sleeping?: boolean
  woke?: boolean
  started?: boolean
  spine?: string
  handle?: string
  pid?: number
}
