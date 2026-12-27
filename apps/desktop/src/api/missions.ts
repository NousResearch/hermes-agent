import type { MissionDetail, MissionsListResponse } from '@/types/missions'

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
