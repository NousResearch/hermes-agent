import type { FsssConfigUpdate, FsssDeactivateResponse, FsssSaveResponse, FsssStatus } from '@/types/fsss'

import { capabilityScoped, hermesApi, type ProfileScope } from './client'

// FSSS — Fallback Server Sticky Session. The state machine lives in
// `agent/fsss.py`; these helpers are the webapp's read/write surface for it.
// Status is machine-global (the armed window persists in the profile home's
// `fsss_state.json`); `profile` only scopes which profile's config the
// read/write touches, so every helper carries the settings request scope.

export function getFsssStatus(profile?: ProfileScope): Promise<FsssStatus> {
  return hermesApi<FsssStatus>({
    ...capabilityScoped(profile),
    path: '/api/fallback/sticky'
  })
}

export function saveFsssConfig(update: FsssConfigUpdate, profile?: ProfileScope): Promise<FsssSaveResponse> {
  return hermesApi<FsssSaveResponse>({
    ...capabilityScoped(profile),
    body: update,
    method: 'PUT',
    path: '/api/fallback/sticky'
  })
}

export function deactivateFsss(profile?: ProfileScope): Promise<FsssDeactivateResponse> {
  return hermesApi<FsssDeactivateResponse>({
    ...capabilityScoped(profile),
    method: 'POST',
    path: '/api/fallback/sticky/deactivate'
  })
}