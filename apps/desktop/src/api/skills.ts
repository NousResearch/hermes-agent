import type {
  OfficialSkillInfo,
  SessionMessage,
  SessionMessagesResponse,
  SkillInfo,
  StarmapGraph
} from '@/types/hermes'
import type { ActionResponse } from '@/types/hermes'
import type { SkillHubPreview, SkillHubScanResult, SkillHubSearchResponse, SkillHubSourcesResponse } from '@/types/skill-hub'

import { capabilityScoped, hermesApi, type ProfileScope, profileScoped } from './client'
import { TOOL_OUTPUT_PREVIEW_CHARS } from './sessions'

export function getSkills(profile?: ProfileScope): Promise<SkillInfo[]> {
  return window.hermesDesktop.api<SkillInfo[]>({
    ...capabilityScoped(profile),
    path: '/api/skills'
  })
}

/** Raw SKILL.md text (frontmatter included) for ANY skill — bundled, hub, or
 *  learned — backing the Capabilities detail pane's full-skill view. */
export function getSkillContent(
  name: string,
  profile?: ProfileScope
): Promise<{ content: string; name: string; path: string }> {
  return window.hermesDesktop.api<{ content: string; name: string; path: string }>({
    ...capabilityScoped(profile),
    path: `/api/skills/content?name=${encodeURIComponent(name)}`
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

/** One recorded source of a memory, checked for access when the detail was read. */
export interface MemorySourceRef {
  available: boolean
  kind: 'chat' | 'file'
  path?: string
  reason?: 'deleted' | 'missing' | 'no_access' | 'remote' | 'unreadable'
  session_id?: string
  title?: string
}

export interface MemorySourceVersion {
  origin: string
  saved_at?: string
  sources: MemorySourceRef[]
}

/** `agent.memory_provenance.describe_source`; older backends omit it. */
export type MemorySource = { attributed: false } | ({ attributed: true; history: MemorySourceVersion[] } & MemorySourceVersion)

/** The backend a Memory Graph read went to, pinned so later reads hit the same owner. */
export interface MemorySourceOwner {
  connectionId: null | string
  profile: null | string
}

export class ExactTranscriptUnsupportedError extends Error {}

/** The cited chat's own messages, by its exact id on `owner`: never its resume tip, a
 *  continuation or a prefix match. Refuses an older server that ignored `exact`. Read as text
 *  only (bounded tool results, `[image]` for attachments): the source preview shows no media. */
export async function getExactSessionTranscript(sessionId: string, owner: MemorySourceOwner): Promise<SessionMessage[]> {
  const query = new URLSearchParams({
    exact: 'true',
    include_compacted: 'true',
    inline_images: 'false',
    limit: '200',
    order: 'latest',
    tool_preview_chars: String(TOOL_OUTPUT_PREVIEW_CHARS)
  })

  if (owner.profile) {
    query.set('profile', owner.profile)
  }

  const page = await hermesApi<SessionMessagesResponse & { exact?: boolean }>({
    ...capabilityScoped(owner),
    path: `/api/sessions/${encodeURIComponent(sessionId)}/messages?${query}`
  })

  if (page.exact !== true) {
    throw new ExactTranscriptUnsupportedError('exact transcript reads are not supported by this backend')
  }

  return page.messages
}

export interface LearningNodeDetail {
  content: string
  kind: 'memory' | 'skill'
  label: string
  ok: boolean
  source?: MemorySource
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

/** One selected phrase of a memory: the full text it was selected in, and where. */
export interface MemoryPhraseCorrection {
  entry: string
  replacement: string
  selected: string
  start: number
}

/** Replace one phrase of a memory. Refused (nothing written) when the saved text is no longer
 *  `entry`; on success the memory's new id and text. */
export function correctLearningNode(
  id: string,
  correction: MemoryPhraseCorrection,
  profile?: ProfileScope
): Promise<{ content: string; id: string; message: string; ok: boolean }> {
  return window.hermesDesktop.api<{ content: string; id: string; message: string; ok: boolean }>({
    ...capabilityScoped(profile),
    path: '/api/learning/node/correct',
    method: 'POST',
    body: { ...correction, id }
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
export function getOfficialSkills(profile?: ProfileScope): Promise<{ skills: OfficialSkillInfo[] }> {
  return window.hermesDesktop.api<{ skills: OfficialSkillInfo[] }>({
    ...capabilityScoped(profile),
    path: '/api/skills/hub/official'
  })
}

export interface SkillHubUpdate {
  name: string
  identifier: string
  source: string
}

/** Hub skills with a newer upstream version (`hermes skills check`). Slow: fetches every source. */
export function getSkillHubUpdates(profile?: ProfileScope): Promise<{ updates: SkillHubUpdate[] }> {
  return window.hermesDesktop.api<{ updates: SkillHubUpdate[] }>({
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

export function scanSkillHub(identifier: string, profile?: null | string): Promise<SkillHubScanResult> {
  return hermesApi<SkillHubScanResult>({
    ...profileScoped(profile),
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
