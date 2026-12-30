import type { MissionControlResponse, 
  MissionDetail,
  MissionEscalationResponse,
  MissionInboxResponse,
  MissionSessionsResponse,
  MissionsListResponse,
  MissionTranscriptResponse
} from '@/types/missions'

import { hermesApi, profileScoped, STARTUP_REQUEST_TIMEOUT_MS } from './client'

// Missions are resolved per profile on the gateway host: the request carries the
// active profile scope, so the router reads that profile's plans root
// (<profile home>/plans); the unscoped default home keeps the operator's ~/plans.
export function listMissions(): Promise<MissionsListResponse> {
  return hermesApi<MissionsListResponse>({
    path: '/api/missions',
    ...profileScoped(),
    timeoutMs: STARTUP_REQUEST_TIMEOUT_MS
  })
}

export function getMission(id: string): Promise<MissionDetail> {
  return hermesApi<MissionDetail>({
    path: `/api/missions/${encodeURIComponent(id)}`,
    ...profileScoped(),
    timeoutMs: STARTUP_REQUEST_TIMEOUT_MS
  })
}

export function getMissionSessions(id: string): Promise<MissionSessionsResponse> {
  return hermesApi<MissionSessionsResponse>({
    path: `/api/missions/${encodeURIComponent(id)}/sessions`,
    ...profileScoped(),
    timeoutMs: STARTUP_REQUEST_TIMEOUT_MS
  })
}

export function getMissionTranscript(id: string, sessionId: string): Promise<MissionTranscriptResponse> {
  return hermesApi<MissionTranscriptResponse>({
    path: `/api/missions/${encodeURIComponent(id)}/sessions/${encodeURIComponent(sessionId)}/messages`,
    ...profileScoped(),
    timeoutMs: STARTUP_REQUEST_TIMEOUT_MS
  })
}

export function postMissionInbox(id: string, text: string): Promise<MissionInboxResponse> {
  return hermesApi<MissionInboxResponse>({
    path: `/api/missions/${encodeURIComponent(id)}/inbox`,
    method: 'POST',
    body: { text },
    ...profileScoped(),
    timeoutMs: STARTUP_REQUEST_TIMEOUT_MS
  })
}

export function postMissionEscalation(
  id: string,
  decision: 'approve' | 'deny',
  text?: string | null
): Promise<MissionEscalationResponse> {
  return hermesApi<MissionEscalationResponse>({
    path: `/api/missions/${encodeURIComponent(id)}/escalation`,
    method: 'POST',
    body: { decision, text: text ?? null },
    ...profileScoped(),
    timeoutMs: STARTUP_REQUEST_TIMEOUT_MS
  })
}

export function pauseMission(id: string): Promise<MissionControlResponse> {
  return hermesApi<MissionControlResponse>({
    path: `/api/missions/${encodeURIComponent(id)}/pause`,
    method: 'POST',
    ...profileScoped(),
    timeoutMs: STARTUP_REQUEST_TIMEOUT_MS
  })
}

export function resumeMission(id: string, token: string): Promise<MissionControlResponse> {
  return hermesApi<MissionControlResponse>({
    path: `/api/missions/${encodeURIComponent(id)}/resume`,
    method: 'POST',
    body: { token },
    ...profileScoped(),
    timeoutMs: STARTUP_REQUEST_TIMEOUT_MS
  })
}

export function sleepMission(id: string): Promise<MissionControlResponse> {
  return hermesApi<MissionControlResponse>({
    path: `/api/missions/${encodeURIComponent(id)}/sleep`,
    method: 'POST',
    ...profileScoped(),
    timeoutMs: STARTUP_REQUEST_TIMEOUT_MS
  })
}

export function wakeMission(id: string): Promise<MissionControlResponse> {
  return hermesApi<MissionControlResponse>({
    path: `/api/missions/${encodeURIComponent(id)}/wake`,
    method: 'POST',
    ...profileScoped(),
    timeoutMs: STARTUP_REQUEST_TIMEOUT_MS
  })
}

export function startMission(id: string): Promise<MissionControlResponse> {
  return hermesApi<MissionControlResponse>({
    path: `/api/missions/${encodeURIComponent(id)}/start`,
    method: 'POST',
    body: {},
    ...profileScoped(),
    timeoutMs: STARTUP_REQUEST_TIMEOUT_MS
  })
}
