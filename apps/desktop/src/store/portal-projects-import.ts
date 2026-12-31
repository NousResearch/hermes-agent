import { randomUuid } from '@hermes/shared'
import { atom } from 'nanostores'

import {
  getSessionMutationSnapshot,
  isInvalidProjectError,
  isUnsupportedProjectMembershipError,
  setSessionProjectMembershipRemote
} from '@/api/sessions'
import { portalProjectsCopy } from '@/app/chat/sidebar/portal/portal-projects-copy'
import type { ProjectMembershipEdit } from '@/hermes'
import { getRuntimeI18nLocale } from '@/i18n/runtime'
import { agentSidebarKey, type AgentSidebarOwner } from '@/store/agent-sidebar-preferences'
import { notify } from '@/store/notifications'
import {
  $portalAgentProjects,
  $portalProjectBackendSupport,
  agentPortalProjectsFor,
  clearLegacyPortalSessionProjectEntries,
  DETACHED_PORTAL_PROJECT,
  type LegacyPortalImportCandidate,
  legacyPortalProjectImportCandidates,
  ownerSupportsProjectMembership,
  recordPortalBackendProjectSupport
} from '@/store/portal-projects'
import {
  applyPortalMembershipReply,
  capturePortalMembershipSource,
  hasPendingPortalMembershipWrite,
  holdPortalMembershipSettlement,
  scopeForPortalOwner,
  syncPortalAgentProjects
} from '@/store/portal-projects-sync'

export interface LegacyPortalImportSummary {
  imported: number
  skipped: number
  failed: number
  missing: number
}

/** Per-owner in-flight flag for the confirmed one-time legacy `localStorage` import. */
export const $portalProjectImporting = atom<Record<string, boolean>>({})

function isNotFoundError(error: unknown): boolean {
  const text = error instanceof Error ? error.message : String(error ?? '')

  return /\b404\b|\bnot_found\b/i.test(text)
}

function isConflictError(error: unknown): boolean {
  const text = error instanceof Error ? error.message : String(error ?? '')

  return /\b409\b|\brevision_conflict\b|\bstale_generation\b/i.test(text)
}

// Candidates are read once, when the import starts. A move made since then owns the chat's
// filing: the import neither writes the old filing over it nor clears or patches what it filed.
// A move still in flight has not changed the filing yet (it files on landing).
function legacyFilingUnchanged(owner: AgentSidebarOwner, candidate: LegacyPortalImportCandidate): boolean {
  return (
    agentPortalProjectsFor($portalAgentProjects.get(), owner).sessionProject[candidate.sessionId] ===
    candidate.projectId
  )
}

function legacyFilingIsCurrent(owner: AgentSidebarOwner, candidate: LegacyPortalImportCandidate): boolean {
  return legacyFilingUnchanged(owner, candidate) && !hasPendingPortalMembershipWrite(owner, candidate.sessionId)
}

type CandidateOutcome =
  | { kind: 'imported'; settle: true }
  | { kind: 'skipped'; settle: boolean }
  | { kind: 'missing'; settle: true }
  | { kind: 'failed'; settle: false; unsupported?: boolean }

async function importOneLegacyCandidate(
  owner: AgentSidebarOwner,
  scope: ReturnType<typeof scopeForPortalOwner>,
  candidate: LegacyPortalImportCandidate
): Promise<CandidateOutcome> {
  let snapshot

  try {
    snapshot = await getSessionMutationSnapshot(candidate.sessionId, scope)
  } catch (err) {
    return isNotFoundError(err) ? { kind: 'missing', settle: true } : { kind: 'failed', settle: false }
  }

  if (!Object.hasOwn(snapshot, 'project_id')) {
    recordPortalBackendProjectSupport(owner, false)

    return { kind: 'failed', settle: false, unsupported: true }
  }

  if (!snapshot.exists) {
    return { kind: 'missing', settle: true }
  }

  if (snapshot.project_id !== null && snapshot.project_id !== undefined) {
    return { kind: 'skipped', settle: true }
  }

  if (!legacyFilingIsCurrent(owner, candidate)) {
    return { kind: 'skipped', settle: false }
  }

  const membership: ProjectMembershipEdit =
    candidate.projectId === DETACHED_PORTAL_PROJECT
      ? { state: 'detached' }
      : { project_id: candidate.projectId, state: 'assigned' }

  const identity = {
    expected_revision: snapshot.runtime_revision,
    ...(typeof snapshot.runtime_generation === 'number' ? { expected_generation: snapshot.runtime_generation } : {}),
    request_id: randomUuid()
  }

  const source = capturePortalMembershipSource(owner, candidate.sessionId)

  try {
    return await holdPortalMembershipSettlement(owner, candidate.sessionId, async () => {
      const res = await setSessionProjectMembershipRemote(candidate.sessionId, membership, scope, { identity })
      const confirmed = Object.hasOwn(res, 'project_id') ? (res.project_id ?? null) : candidate.projectId

      // A move that settled since the check is newer than this write; one started meanwhile is ordered
      // against it by revision, and settles only after this reply.
      if (legacyFilingUnchanged(owner, candidate)) {
        applyPortalMembershipReply(owner, candidate.sessionId, confirmed, res.revision, source)
      }

      return { kind: 'imported', settle: true } as const
    })
  } catch (err) {
    return classifyImportWriteError(owner, err)
  }
}

function classifyImportWriteError(owner: AgentSidebarOwner, err: unknown): CandidateOutcome {
  if (isNotFoundError(err)) {
    return { kind: 'missing', settle: true }
  }

  if (isConflictError(err) || isInvalidProjectError(err)) {
    // Concurrent write won or project is archived/deleted — never re-fetch a fresh fence; keep entry intact.
    return { kind: 'skipped', settle: false }
  }

  if (isUnsupportedProjectMembershipError(err)) {
    recordPortalBackendProjectSupport(owner, false)

    return { kind: 'failed', settle: false, unsupported: true }
  }

  return { kind: 'failed', settle: false }
}

function notifyLegacyImportSummary(summary: LegacyPortalImportSummary): void {
  const copy = portalProjectsCopy(getRuntimeI18nLocale())

  if (summary.failed > 0) {
    notify({ durationMs: 5_000, kind: 'error', message: copy.importPartial(summary.imported, summary.failed) })
  } else if (summary.imported > 0) {
    notify({ durationMs: 4_000, kind: 'success', message: copy.importDone(summary.imported) })
  } else {
    notify({ durationMs: 3_500, kind: 'info', message: copy.importNothing })
  }
}

/** One-time confirmed, snapshot-fenced import of legacy `localStorage` `sessionProject` filings for
 *  one `(connectionId, profile)` owner onto a `project_id`-capable backend. */
export async function importLegacyPortalProjectMemberships(
  owner: AgentSidebarOwner,
  options?: { silent?: boolean }
): Promise<LegacyPortalImportSummary> {
  const key = agentSidebarKey(owner)

  if ($portalProjectImporting.get()[key]) {
    return { failed: 0, imported: 0, missing: 0, skipped: 0 }
  }

  const entry = agentPortalProjectsFor($portalAgentProjects.get(), owner)
  const supported = ownerSupportsProjectMembership(owner, undefined, $portalProjectBackendSupport.get())
  const candidates = legacyPortalProjectImportCandidates(entry, supported)

  if (candidates.length === 0) {
    return { failed: 0, imported: 0, missing: 0, skipped: 0 }
  }

  $portalProjectImporting.set({ ...$portalProjectImporting.get(), [key]: true })
  const scope = scopeForPortalOwner(owner)
  const settled: LegacyPortalImportCandidate[] = []
  const summary: LegacyPortalImportSummary = { failed: 0, imported: 0, missing: 0, skipped: 0 }

  try {
    for (let i = 0; i < candidates.length; i += 1) {
      const candidate = candidates[i]
      const outcome = await importOneLegacyCandidate(owner, scope, candidate)

      summary[outcome.kind] += 1

      if (outcome.settle) {
        settled.push(candidate)
      }

      if (outcome.kind === 'failed' && outcome.unsupported) {
        summary.failed += candidates.length - i - 1

        break
      }
    }

    clearLegacyPortalSessionProjectEntries(
      owner,
      settled.filter(candidate => legacyFilingIsCurrent(owner, candidate)).map(candidate => candidate.sessionId)
    )

    if (summary.imported > 0) {
      void syncPortalAgentProjects(owner)
    }

    if (!options?.silent) {
      notifyLegacyImportSummary(summary)
    }

    return summary
  } finally {
    const { [key]: _done, ...rest } = $portalProjectImporting.get()
    $portalProjectImporting.set(rest)
  }
}
