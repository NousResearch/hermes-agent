import type { MissionDetail, MissionsListResponse } from '@/types/missions'

import { hermesApi, STARTUP_REQUEST_TIMEOUT_MS } from './client'

// Missions live on the gateway host (the plans root), not in a profile store,
// so these reads are host-global: no profile scope rides along.
export function listMissions(): Promise<MissionsListResponse> {
  return hermesApi<MissionsListResponse>({
    path: '/api/missions',
    timeoutMs: STARTUP_REQUEST_TIMEOUT_MS
  })
}

export function getMission(id: string): Promise<MissionDetail> {
  return hermesApi<MissionDetail>({
    path: `/api/missions/${encodeURIComponent(id)}`,
    timeoutMs: STARTUP_REQUEST_TIMEOUT_MS
  })
}
