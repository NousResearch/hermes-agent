import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'

import { capabilityScoped, hermesApi } from '@/api/client'
import { isMissingRestEndpoint } from '@/lib/gateway-rpc'
import { changeNoticeConnectionMatches, normalizeChangeProfile } from '@/store/change-notice-keys'
import { $projectsChangeTick, type ProjectsChangeNotice, projectsChangeNoticeForTick } from '@/store/live-sync'
import { $profiles } from '@/store/profile'

import { useSimplifiedOwner } from '../use-simplified-agents'

/** One answer of `GET /api/files/project-paths` (`projects_db.find_project_paths`). */
export interface ProjectPathHit {
  kind: 'directory' | 'file' | 'project'
  project_id: string
  project_name: string
  /** `Project A/docs/Notes.md`: typing it back lists that entry again. */
  display: string
  /** Absolute on the agent's machine; null for a project. */
  path: null | string
}

export interface AgentProjectPathHit extends ProjectPathHit {
  /** The connection whose agent answered: its file opens through that machine only. */
  connectionId: null | string
  /** The agent (profile) whose project answered. */
  profile: string
}

/** The current search's answers: only those of exactly this scope (connection, agents, query and
 *  project-tree revision), whether they are still coming, and whether a backend failed to answer.
 *  An older backend without the endpoint is neither: it simply has no answers. */
export interface ProjectPathSearch {
  failed: boolean
  hits: AgentProjectPathHit[]
  pending: boolean
}

const SEARCH_DEBOUNCE_MS = 200
const IDLE: ProjectPathSearch = { failed: false, hits: [], pending: false }

/** Does a `projects.changed` notice touch one of these agents' project trees on this connection? */
export function projectsNoticeTouches(notice: ProjectsChangeNotice, owner: null | string, profiles: string[]): boolean {
  if (notice.connectionId === null && notice.profiles === null) {
    return true
  }

  if (!changeNoticeConnectionMatches(notice.connectionId, owner)) {
    return false
  }

  const names = new Set(profiles.map(normalizeChangeProfile))

  return notice.profiles === null || notice.profiles.some(profile => names.has(profile))
}

/** Counts project-tree changes of these agents, so a folder taken off a project (or a project
 *  archived) drops its answers while the search text stays the same. Each notice is judged as it
 *  is published, not at render: back-to-back notices are batched into one render, which would
 *  show only the last one and miss a matching notice followed by another connection's. */
function useProjectTreeRevision(owner: null | string, profileKey: string): number {
  const [revision, setRevision] = useState(0)

  useEffect(
    () =>
      $projectsChangeTick.listen(tick => {
        if (tick > 0 && projectsNoticeTouches(projectsChangeNoticeForTick(tick), owner, JSON.parse(profileKey))) {
          setRevision(current => current + 1)
        }
      }),
    [owner, profileKey]
  )

  return revision
}

/** Projects by name and their files by a `<project>/<path>` query, from the agents on this window's
 *  machine only: a file hit opens through this window's file preview, so another machine's paths are
 *  never asked for. Answers are kept under the full scope that produced them, so switching
 *  connection, losing an agent or changing a project's folders never shows an older scope's rows. */
export function useProjectPathSearch(query: string): ProjectPathSearch {
  const profiles = useStore($profiles)
  const owner = useSimplifiedOwner()
  const profileKey = JSON.stringify(profiles.map(profile => profile.name))
  const revision = useProjectTreeRevision(owner, profileKey)
  const scope = JSON.stringify([owner, profileKey, query, revision])
  const [answer, setAnswer] = useState<ProjectPathSearch & { scope: string }>({ ...IDLE, scope: '' })

  useEffect(() => {
    if (!query) {
      return
    }

    let cancelled = false
    const names: string[] = JSON.parse(profileKey)

    const timer = window.setTimeout(async () => {
      const answers = await Promise.allSettled(
        names.map(async profile => {
          const response = await hermesApi<{ results: ProjectPathHit[] }>({
            ...capabilityScoped({ connectionId: owner ?? undefined, profile }),
            path: `/api/files/project-paths?q=${encodeURIComponent(query)}&profile=${encodeURIComponent(profile)}`
          })

          return response.results.map(hit => ({ ...hit, connectionId: owner, profile }))
        })
      )

      if (!cancelled) {
        setAnswer({
          failed: answers.some(result => result.status === 'rejected' && !isMissingRestEndpoint(result.reason)),
          hits: answers.flatMap(result => (result.status === 'fulfilled' ? result.value : [])),
          pending: false,
          scope
        })
      }
    }, SEARCH_DEBOUNCE_MS)

    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [owner, profileKey, query, scope])

  if (!query) {
    return IDLE
  }

  if (answer.scope !== scope) {
    return { ...IDLE, pending: true }
  }

  return { failed: answer.failed, hits: answer.hits, pending: false }
}
