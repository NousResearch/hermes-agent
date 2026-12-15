import { Codicon } from '@/components/ui/codicon'
import { RowButton } from '@/components/ui/row-button'
import { normalizeOrLocalPreviewTarget } from '@/lib/local-preview'
import { notifyError } from '@/store/notifications'
import { openPreview } from '@/store/preview'

import { usePortalProjectsCopy } from './portal-projects-copy'
import { PortalSectionHeader } from './portal-section-header'
import type { AgentProjectPathHit } from './use-project-path-search'

const ICON: Record<AgentProjectPathHit['kind'], string> = {
  directory: 'folder',
  file: 'file',
  project: 'root-folder'
}

interface PortalPathResultsProps {
  hits: AgentProjectPathHit[]
  /** Replace the search text: a project or folder hit browses into itself. */
  onQuery: (query: string) => void
}

/** Search answers that are not chats: projects by name, and files under a project's folders by a
 *  `<project>/<path>` query. A project or folder steps into itself; a file opens in the preview. */
export function PortalPathResults({ hits, onQuery }: PortalPathResultsProps) {
  const copy = usePortalProjectsCopy()

  if (hits.length === 0) {
    return null
  }

  // Two agents can each hold a "Project A": name the agent only when the answers span several.
  const showAgent = new Set(hits.map(hit => hit.profile)).size > 1

  const open = async (hit: AgentProjectPathHit) => {
    if (hit.kind !== 'file' || !hit.path) {
      onQuery(`${hit.display}/`)

      return
    }

    // The file is read and its tab kept under the agent that answered, never the chat on screen.
    const owner = { connectionId: hit.connectionId ?? undefined, profile: hit.profile }

    try {
      const target = await normalizeOrLocalPreviewTarget(hit.path, null, { owner })

      if (!target) {
        throw new Error(copy.pathOpenFailed(hit.display))
      }

      openPreview(target, undefined, undefined, hit.profile, hit.connectionId)
    } catch (error) {
      notifyError(error, copy.pathOpenFailed(hit.display))
    }
  }

  return (
    <section aria-label={copy.pathResults} className="portal-section" data-slot="project-path-results">
      <PortalSectionHeader count={hits.length} label={copy.pathResults} />
      {hits.map(hit => (
        <div className="portal-session-item" key={`${hit.profile}\u0000${hit.kind}\u0000${hit.path ?? hit.project_id}`}>
          <RowButton className="portal-session-row" data-kind={hit.kind} onClick={() => void open(hit)}>
            <Codicon className="shrink-0" name={ICON[hit.kind]} />
            <span className="portal-session-title">{hit.display}</span>
            {showAgent && <span className="portal-session-meta">{hit.profile}</span>}
          </RowButton>
        </div>
      ))}
    </section>
  )
}
