import type { OfficialSkillInfo, SkillInfo, StarmapGraph } from '@/types/hermes'
import type { ActionResponse } from '@/types/hermes'
import type { CatalogSource } from '@/types/skill-catalog'
import type { SkillHubPreview, SkillHubScanResult, SkillHubSearchResponse, SkillHubSourcesResponse } from '@/types/skill-hub'

import { capabilityScoped, hermesApi, type ProfileScope, profileScoped } from './client'

export function getSkills(profile?: ProfileScope): Promise<SkillInfo[]> {
  return window.hermesDesktop.api<SkillInfo[]>({
    ...capabilityScoped(profile),
    path: '/api/skills'
  })
}

export interface SkillContent {
  content: string
  /** The skill's supporting files (`references/…`, `templates/…`, `scripts/…`, `assets/…`); older backends omit it. */
  files?: string[]
  name: string
  path: string
}

/** Raw SKILL.md text (frontmatter included) for ANY skill — bundled, hub, or
 *  learned — backing the Capabilities detail pane's full-skill view. With
 *  `file`, one of its supporting files instead. */
export function getSkillContent(name: string, profile?: ProfileScope, file?: string): Promise<SkillContent> {
  const fileParam = file ? `&file=${encodeURIComponent(file)}` : ''

  return window.hermesDesktop.api<SkillContent>({
    ...capabilityScoped(profile),
    path: `/api/skills/content?name=${encodeURIComponent(name)}${fileParam}`
  })
}

/** Overwrite one supporting file of a skill (the user's own edit: no approval gate). */
export function saveSkillFile(
  name: string,
  file: string,
  content: string,
  profile?: ProfileScope
): Promise<{ message?: string; success: boolean }> {
  return window.hermesDesktop.api<{ message?: string; success: boolean }>({
    ...capabilityScoped(profile),
    path: '/api/skills/content',
    method: 'PUT',
    body: { name, file_path: file, content }
  })
}

export function setSkillEnabled(
  name: string,
  enabled: boolean,
  profile?: ProfileScope
): Promise<{ ok: boolean; name: string; enabled: boolean }> {
  return window.hermesDesktop.api<{ ok: boolean; name: string; enabled: boolean }>({
    ...capabilityScoped(profile),
    path: '/api/skills/toggle',
    method: 'PUT',
    body: { name, enabled }
  })
}

/** Lock/unlock a skill against AGENT edits (`hermes curator lock`); the user's own edits stay allowed. */
export function setSkillLocked(
  name: string,
  locked: boolean,
  profile?: ProfileScope
): Promise<{ ok: boolean; name: string; locked: boolean }> {
  return window.hermesDesktop.api<{ ok: boolean; name: string; locked: boolean }>({
    ...capabilityScoped(profile),
    path: '/api/skills/lock',
    method: 'PUT',
    body: { name, locked }
  })
}

export function getStarmapGraph(): Promise<StarmapGraph> {
  return hermesApi<StarmapGraph>({
    ...profileScoped(),
    // Backend REST contract — stays /api/learning even though the UI feature is
    // now "star map". Renaming this would break against an un-upgraded backend.
    path: '/api/learning/graph'
  })
}

export interface LearningNodeDetail {
  content: string
  kind: 'memory' | 'skill'
  label: string
  ok: boolean
}

export function getLearningNode(id: string, profile?: ProfileScope): Promise<LearningNodeDetail> {
  return window.hermesDesktop.api<LearningNodeDetail>({
    ...capabilityScoped(profile),
    path: `/api/learning/node?id=${encodeURIComponent(id)}`
  })
}

export function deleteLearningNode(id: string, profile?: ProfileScope): Promise<{ message: string; ok: boolean }> {
  return window.hermesDesktop.api<{ message: string; ok: boolean }>({
    ...capabilityScoped(profile),
    path: '/api/learning/node',
    method: 'DELETE',
    body: { id }
  })
}

export function editLearningNode(
  id: string,
  content: string,
  profile?: ProfileScope
): Promise<{ message: string; ok: boolean }> {
  return window.hermesDesktop.api<{ message: string; ok: boolean }>({
    ...capabilityScoped(profile),
    path: '/api/learning/node',
    method: 'PUT',
    body: { content, id }
  })
}

// ---------------------------------------------------------------------------
// Skills hub — search / preview / scan / install (parity with `hermes skills`
// and the dashboard's Browse-hub tab). Installs spawn background actions whose
// logs are tailed via getActionStatus().
// ---------------------------------------------------------------------------

const HUB_REQUEST_TIMEOUT_MS = 45_000

/** The full built-in optional-skills catalog (local checkout scan — fast),
 *  with per-profile installed flags. Feeds the Capabilities Skills list's
 *  "available to install" rows. */
export function getOfficialSkills(profile?: ProfileScope): Promise<{ skills: OfficialSkillInfo[]; provider_sources?: CatalogSource[] }> {
  return window.hermesDesktop.api<{ skills: OfficialSkillInfo[]; provider_sources?: CatalogSource[] }>({
    ...capabilityScoped(profile),
    path: '/api/skills/hub/official'
  })
}

export interface SkillHubUpdate {
  /** Stock hub rows: a hub skill whose upstream source has a newer version. */
  name?: string
  identifier: string
  source?: string
  /** Provider check rows (`check` method, keyed by identifier): only `update_available` rows are listed. */
  installed_version?: string | null
  latest_version?: string | null
  state?: 'current' | 'update_available' | 'removed' | 'pending' | 'unavailable' | 'blocked'
  installation_revision?: string | null
}

export interface SkillHubUpdatesResponse {
  updates: SkillHubUpdate[]
  /** A provider source whose check failed; its managed installs have no verdict. */
  provider_errors?: { source: string; code: string; message: string }[]
}

/** Hub skills with a newer upstream version (`hermes skills check`), plus provider check rows. Slow: fetches every source. */
export function getSkillHubUpdates(profile?: ProfileScope): Promise<SkillHubUpdatesResponse> {
  return window.hermesDesktop.api<SkillHubUpdatesResponse>({
    ...capabilityScoped(profile),
    path: '/api/skills/hub/updates',
    timeoutMs: 120_000
  })
}

export function getSkillHubSources(profile?: null | string): Promise<SkillHubSourcesResponse> {
  return hermesApi<SkillHubSourcesResponse>({
    ...profileScoped(profile),
    path: '/api/skills/hub/sources',
    timeoutMs: HUB_REQUEST_TIMEOUT_MS
  })
}

export function searchSkillsHub(
  query: string,
  source = 'all',
  limit = 20,
  profile?: null | string
): Promise<SkillHubSearchResponse> {
  const params = new URLSearchParams({ q: query, source, limit: String(limit) })

  return hermesApi<SkillHubSearchResponse>({
    ...profileScoped(profile),
    path: `/api/skills/hub/search?${params.toString()}`,
    timeoutMs: HUB_REQUEST_TIMEOUT_MS
  })
}

export function previewSkillHub(identifier: string, profile?: ProfileScope): Promise<SkillHubPreview> {
  return window.hermesDesktop.api<SkillHubPreview>({
    ...capabilityScoped(profile),
    path: `/api/skills/hub/preview?identifier=${encodeURIComponent(identifier)}`,
    timeoutMs: HUB_REQUEST_TIMEOUT_MS
  })
}

export function scanSkillHub(identifier: string, profile?: ProfileScope): Promise<SkillHubScanResult> {
  return window.hermesDesktop.api<SkillHubScanResult>({
    ...capabilityScoped(profile),
    path: `/api/skills/hub/scan?identifier=${encodeURIComponent(identifier)}`,
    timeoutMs: HUB_REQUEST_TIMEOUT_MS
  })
}

export function installSkillFromHub(identifier: string, profile?: ProfileScope): Promise<ActionResponse> {
  return window.hermesDesktop.api<ActionResponse>({
    ...capabilityScoped(profile),
    path: '/api/skills/hub/install',
    method: 'POST',
    body: { identifier }
  })
}

export function uninstallSkillFromHub(name: string, profile?: ProfileScope): Promise<ActionResponse> {
  return window.hermesDesktop.api<ActionResponse>({
    ...capabilityScoped(profile),
    path: '/api/skills/hub/uninstall',
    method: 'POST',
    body: { name }
  })
}

export function updateSkillsFromHub(profile?: ProfileScope): Promise<ActionResponse> {
  return window.hermesDesktop.api<ActionResponse>({
    ...capabilityScoped(profile),
    path: '/api/skills/hub/update',
    method: 'POST',
    body: {}
  })
}
