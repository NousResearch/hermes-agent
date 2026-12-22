// Project context sources: the file paths and links a project's new chats may
// consult, edited beside the project's context note in the project dialog.
//
// Sources ride the first-prompt handoff as a compact INDEX — never inlined or
// prefetched content: the fresh session opens a source through its approved
// file/link tools only when the task calls for it, so a large project keeps a
// small first prompt.
//
// Storage is keyed by (agent owner, project id) for portal projects — the same
// backend project can sit under two owners with different context, so a source
// list never crosses owners — and by project id alone for classic projects,
// which have no owner dimension. Records carry paths and URLs only — never file
// content and never credentials (a URL's userinfo is rejected at intake).

import { translateNow } from '@/i18n/runtime'
import { selectDesktopPaths } from '@/lib/desktop-fs'
import { Codecs, persistentAtom } from '@/lib/persisted'
import { agentSidebarKey, type AgentSidebarOwner } from '@/store/agent-sidebar-preferences'

export const PROJECT_SOURCES_TAG = 'project-sources'

// The index stays a pointer, not a payload: a bounded entry count and a bounded
// block size keep even a large source list from crowding the first prompt.
export const PROJECT_SOURCES_MAX_ENTRIES = 32
export const PROJECT_SOURCES_MAX_INDEX_CHARS = 2_000

export interface ProjectFileSource {
  kind: 'file'
  path: string
}

export interface ProjectLinkSource {
  kind: 'link'
  url: string
}

export type ProjectSource = ProjectFileSource | ProjectLinkSource

/** Accept ordinary http(s) links — GitHub, Google Drive, anything reachable —
 *  and reject anything that would store credentials: a URL's userinfo is never
 *  kept, and non-web schemes are not links the agent's tools can open. */
export function normalizeProjectLinkUrl(raw: string): null | string {
  const trimmed = raw.trim()

  if (!trimmed) {
    return null
  }

  let url: URL

  try {
    url = new URL(trimmed)
  } catch {
    return null
  }

  if ((url.protocol !== 'http:' && url.protocol !== 'https:') || url.username || url.password) {
    return null
  }

  return url.toString()
}

/** The row label a source shows in the dialog: a file's basename, a link's
 *  host + path. Derived, never stored, so it cannot drift from the record. */
export function projectSourceLabel(source: ProjectSource): string {
  if (source.kind === 'file') {
    const parts = source.path.replace(/[/\\]+$/, '').split(/[/\\]/)

    return parts[parts.length - 1] || source.path
  }

  try {
    const url = new URL(source.url)
    const tail = url.pathname === '/' ? '' : url.pathname

    return `${url.hostname}${tail}`
  } catch {
    return source.url
  }
}

function sanitizeSource(value: unknown): null | ProjectSource {
  if (!value || typeof value !== 'object') {
    return null
  }

  const candidate = value as { kind?: unknown; path?: unknown; url?: unknown }

  if (candidate.kind === 'file' && typeof candidate.path === 'string' && candidate.path.trim()) {
    return { kind: 'file', path: candidate.path }
  }

  if (candidate.kind === 'link' && typeof candidate.url === 'string') {
    const url = normalizeProjectLinkUrl(candidate.url)

    return url ? { kind: 'link', url } : null
  }

  return null
}

function sourceKey(source: ProjectSource): string {
  return source.kind === 'file' ? `file:${source.path}` : `link:${source.url}`
}

/** The persisted shape's guard: unknown keys and entries drop, duplicates
 *  collapse, and an emptied project's record disappears (mirrors the codecs'
 *  empty → removed convention). Runs on every storage read AND every write. */
function sanitizeProjectSourcesMap(value: unknown): Record<string, ProjectSource[]> {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    return {}
  }

  const result: Record<string, ProjectSource[]> = {}

  for (const [projectId, entries] of Object.entries(value as Record<string, unknown>)) {
    if (!Array.isArray(entries)) {
      continue
    }

    const seen = new Set<string>()
    const sources: ProjectSource[] = []

    for (const entry of entries) {
      const source = sanitizeSource(entry)

      if (!source || seen.has(sourceKey(source))) {
        continue
      }

      seen.add(sourceKey(source))
      sources.push(source)
    }

    if (sources.length) {
      result[projectId] = sources
    }
  }

  return result
}

/** The storage key for one project's source list: owner-scoped for portal
 *  projects (the same backend project id can sit under two owners), bare for
 *  classic projects. The key separator cannot occur inside either half. */
export function projectSourceKey(projectId: string, owner?: AgentSidebarOwner | null): string {
  return owner ? `${agentSidebarKey(owner)}\u0000${projectId}` : projectId
}

export const $projectSources = persistentAtom<Record<string, ProjectSource[]>>(
  'hermes.desktop.projectSources.v1',
  {},
  Codecs.json(sanitizeProjectSourcesMap)
)

export function projectSourcesFor(projectId: string, owner?: AgentSidebarOwner | null): ProjectSource[] {
  return $projectSources.get()[projectSourceKey(projectId, owner)] ?? []
}

/** Commit one project's source list (the dialog's explicit save). An empty
 *  list removes the project's record. */
export function setProjectSources(projectId: string, sources: ProjectSource[], owner?: AgentSidebarOwner | null): void {
  const key = projectSourceKey(projectId, owner)
  const sanitized = sanitizeProjectSourcesMap({ [key]: sources })
  const next = { ...$projectSources.get() }

  if (sanitized[key]) {
    next[key] = sanitized[key]
  } else {
    delete next[key]
  }

  $projectSources.set(next)
}

/** Multi-select file pick for the project's sources, mirroring
 *  `pickProjectFolders`: one native dialog, absolute paths. No remote scope —
 *  a file source is read by the agent where it runs, and only the local picker
 *  yields paths on that machine. */
export async function pickProjectSourceFiles(): Promise<string[]> {
  return selectDesktopPaths({
    title: translateNow('sidebar.projects.addFiles'),
    multiple: true
  })
}

const SOURCES_INDEX_INTRO =
  'Reference sources for this project. Open a source with the approved file/link tools only when it is relevant to the task — this index lists references, not content.'

/** Format the project's source index for the first-prompt injection. An empty
 *  list injects nothing; the entry count and block size are both bounded. */
export function formatProjectSourcesIndex(sources: ProjectSource[]): string {
  if (!sources.length) {
    return ''
  }

  const lines: string[] = []
  let omitted = 0

  for (const source of sources) {
    if (lines.length >= PROJECT_SOURCES_MAX_ENTRIES) {
      omitted = sources.length - PROJECT_SOURCES_MAX_ENTRIES

      break
    }

    lines.push(source.kind === 'file' ? `- file: ${source.path}` : `- link: ${source.url}`)
  }

  if (omitted > 0) {
    lines.push(`… and ${omitted} more`)
  }

  let body = lines.join('\n')

  if (body.length > PROJECT_SOURCES_MAX_INDEX_CHARS) {
    body = `${body.slice(0, PROJECT_SOURCES_MAX_INDEX_CHARS).trimEnd()}\n…[truncated]`
  }

  return `<${PROJECT_SOURCES_TAG}>\n${SOURCES_INDEX_INTRO}\n${body}\n</${PROJECT_SOURCES_TAG}>`
}