import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'

import { capabilityScoped, hermesApi } from '@/api/client'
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
  /** The agent (profile) whose project answered. */
  profile: string
}

const SEARCH_DEBOUNCE_MS = 200

/** Projects by name and their files by a `<project>/<path>` query, from the agents on this window's
 *  machine only: a file hit opens through this window's file preview, so another machine's paths are
 *  never asked for. A backend without the endpoint answers nothing. */
export function useProjectPathSearch(query: string): AgentProjectPathHit[] {
  const profiles = useStore($profiles)
  const owner = useSimplifiedOwner()
  const profileKey = JSON.stringify(profiles.map(profile => profile.name))
  const [state, setState] = useState<{ hits: AgentProjectPathHit[]; query: string }>({ hits: [], query: '' })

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

          return response.results.map(hit => ({ ...hit, profile }))
        })
      )

      if (!cancelled) {
        setState({ hits: answers.flatMap(answer => (answer.status === 'fulfilled' ? answer.value : [])), query })
      }
    }, SEARCH_DEBOUNCE_MS)

    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [owner, profileKey, query])

  // A stale answer never shows under a newer query.
  return query && state.query === query ? state.hits : []
}
