import { useStore } from '@nanostores/react'
import { useEffect, useMemo, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { Codicon } from '@/components/ui/codicon'
import { Dialog, DialogContent, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { sessionTitle } from '@/lib/chat-runtime'
import { agentSidebarKey } from '@/store/agent-sidebar-preferences'
import { $portalAgentProjects, agentPortalProjectsFor } from '@/store/portal-projects'
import { moveSessionToPortalProjectSynced, restorePortalSessionMembershipSynced } from '@/store/portal-projects-sync'
import { confirmedPortalSessionMoveUndo, portalSessionMoveState } from '@/store/portal-session-move'
import { $sessionDotStateById, hasLiveTurn } from '@/store/session-dot-state'
import type { SessionInfo } from '@/types/hermes'

import { agentKey, agentOwner, type SimplifiedAgent } from '../use-simplified-agents'

import {
  applySearchMove,
  hitKey,
  planSearchMove,
  type SearchMoveGroup,
  type SearchMoveHit,
  type SearchMoveOutcome,
  type SearchMoveTarget,
  type SearchMoveVerdict,
  type SearchMoveWriter,
  type SearchUndoStatus,
  undoSearchMove
} from './search-move'
import { type SearchMoveCopy, useSearchMoveCopy } from './search-move-copy'

interface SearchAgents {
  agents: SimplifiedAgent[]
  sessionsByAgent: Map<string, SessionInfo[]>
}

interface PortalSearchMoveProps {
  agents: SearchAgents
  onSelectingChange: (selecting: boolean) => void
  /** Select is offered only while a search lists matching chats. */
  searching: boolean
  selecting: boolean
}

const isBusy = (hit: SearchMoveHit) => hasLiveTurn($sessionDotStateById.get()[hit.sessionId] ?? 'idle')

/** The live stores and the same synced write and Undo the chat menu's Move to project uses. */
const WRITER: SearchMoveWriter = {
  busy: isBusy,
  currentProjectId: hit => portalSessionMoveState(hit.owner, hit.sessionId).currentProjectId,
  move: async (hit, target) => {
    // Undo needs the chat's confirmed project: an unknown one is never saved as "no project".
    const undo = await confirmedPortalSessionMoveUndo(hit.owner, hit.sessionId, target.project)

    // Search-only chats may start a turn while the gateway reads their original project.
    if (isBusy(hit)) {
      return 'busy'
    }

    if (!undo) {
      return null
    }

    let skipped = false
    const moved = await moveSessionToPortalProjectSynced(hit.owner, hit.sessionId, target.project, {
      busy: () => {
        skipped = isBusy(hit)

        return skipped
      }
    })

    return skipped ? 'busy' : moved ? undo : null
  }
}

const restore = (hit: SearchMoveHit, undo: Parameters<typeof restorePortalSessionMembershipSynced>[2]) =>
  restorePortalSessionMembershipSynced(hit.owner, hit.sessionId, undo)

function ownerLabelFor(agent: SimplifiedAgent, spansMachines: boolean): string {
  return spansMachines && agent.gateway ? `${agent.label} · ${agent.gateway}` : agent.label
}

/** Each listed agent's matching chats as checkable hits (drafts have nothing to move). */
function useSearchHits(agents: SearchAgents): { agent: SimplifiedAgent; hits: SearchMoveHit[] }[] {
  return useMemo(() => {
    const spansMachines = new Set(agents.agents.map(agent => agent.connectionId ?? '')).size > 1

    return agents.agents
      .map(agent => ({
        agent,
        hits: (agents.sessionsByAgent.get(agentKey(agent)) ?? [])
          .filter(row => !row.provisional)
          .map(row => ({
            owner: agentOwner(agent),
            ownerLabel: ownerLabelFor(agent, spansMachines),
            sessionId: row.id,
            title: sessionTitle(row)
          }))
      }))
      .filter(entry => entry.hits.length > 0)
  }, [agents])
}

function verdictText(verdict: SearchMoveVerdict, hit: SearchMoveHit, copy: SearchMoveCopy): string {
  switch (verdict) {
    case 'move':
      return copy.willMove
    case 'busy':
      return copy.busy
    case 'other-agent':
      return copy.otherAgent(hit.ownerLabel)
    case 'already-there':
      return copy.alreadyThere
  }
}

function outcomeText(outcome: SearchMoveOutcome, undone: SearchUndoStatus | undefined, copy: SearchMoveCopy): string {
  if (undone) {
    return undone === 'restored' ? copy.restored : copy.kept
  }

  if (outcome.status === 'moved') {
    return copy.moved
  }

  return outcome.status === 'failed' ? copy.failed : verdictText(outcome.verdict, outcome.hit, copy)
}

/** Search results' select mode: check chats under any agent, then move them into one project. */
export function PortalSearchMove({ agents, onSelectingChange, searching, selecting }: PortalSearchMoveProps) {
  const copy = useSearchMoveCopy()
  const dots = useStore($sessionDotStateById)
  const groups = useSearchHits(agents)
  const [checked, setChecked] = useState<SearchMoveHit[]>([])
  const [dialogOpen, setDialogOpen] = useState(false)

  useEffect(() => {
    if (!selecting) {
      setChecked([])
      setDialogOpen(false)
    }
  }, [selecting])

  if (!searching || (!selecting && groups.length === 0)) {
    return null
  }

  if (!selecting) {
    return (
      <div className="flex justify-end px-2" data-slot="search-select-bar">
        <Button aria-label={copy.selectLabel} onClick={() => onSelectingChange(true)} size="xs" variant="ghost">
          <Codicon name="checklist" size="0.75rem" />
          {copy.select}
        </Button>
      </div>
    )
  }

  const checkedKeys = new Set(checked.map(hitKey))
  const listedKeys = new Set(groups.flatMap(group => group.hits.map(hitKey)))
  // A changed query keeps earlier checks: they stay listed here, still removable, so the count
  // and the move never include a chat the user can't see.
  const retained = checked.filter(hit => !listedKeys.has(hitKey(hit)))

  const toggle = (hit: SearchMoveHit, on: boolean) =>
    setChecked(current => (on ? [...current, hit] : current.filter(item => hitKey(item) !== hitKey(hit))))

  const renderRow = (hit: SearchMoveHit) => {
    const key = hitKey(hit)
    const working = hasLiveTurn(dots[hit.sessionId] ?? 'idle')

    return (
      <label
        className="portal-session-item portal-session-row flex cursor-pointer items-center gap-2"
        data-slot="search-select-row"
        key={key}
      >
        <Checkbox
          aria-label={copy.checkLabel(hit.title)}
          checked={checkedKeys.has(key)}
          onCheckedChange={value => toggle(hit, value === true)}
        />
        <span className="portal-session-title">{hit.title}</span>
        {working && <span className="portal-session-meta">{copy.working}</span>}
      </label>
    )
  }

  return (
    <section className="portal-section" data-slot="search-select">
      {groups.map(({ agent, hits }) => (
        <div data-slot="search-select-agent" key={agentKey(agent)}>
          <div className="portal-section-header">
            <span className="portal-section-title">
              <span className="portal-section-label">{hits[0].ownerLabel}</span>
            </span>
          </div>
          {hits.map(renderRow)}
        </div>
      ))}
      {retained.length > 0 && (
        <div data-slot="search-select-retained">
          <div className="portal-section-header">
            <span className="portal-section-title">
              <span className="portal-section-label">{copy.notInResults}</span>
            </span>
          </div>
          {retained.map(renderRow)}
        </div>
      )}
      <div className="flex items-center gap-2 px-2 py-1.5" data-slot="search-select-tray">
        <span className="portal-session-meta grow" role="status">
          {copy.selected(checked.length)}
        </span>
        <Button onClick={() => onSelectingChange(false)} size="xs" variant="ghost">
          {copy.cancel}
        </Button>
        <Button disabled={checked.length === 0} onClick={() => setDialogOpen(true)} size="xs">
          {copy.moveTo}
        </Button>
      </div>
      {dialogOpen && (
        <SearchMoveDialog
          agents={agents}
          hits={checked}
          onClose={moved => {
            setDialogOpen(false)

            if (moved) {
              onSelectingChange(false)
            }
          }}
        />
      )}
    </section>
  )
}

function useTargets(agents: SearchAgents): SearchMoveTarget[] {
  const all = useStore($portalAgentProjects)

  return useMemo(() => {
    const spansMachines = new Set(agents.agents.map(agent => agent.connectionId ?? '')).size > 1

    return agents.agents.flatMap(agent => {
      const owner = agentOwner(agent)

      return agentPortalProjectsFor(all, owner)
        .projects.filter(project => !project.archived)
        .map(project => ({ owner, ownerLabel: ownerLabelFor(agent, spansMachines), project }))
    })
  }, [agents, all])
}

const targetKey = (target: SearchMoveTarget) => JSON.stringify([agentSidebarKey(target.owner), target.project.id])

function SearchMoveDialog({
  agents,
  hits,
  onClose
}: {
  agents: SearchAgents
  hits: SearchMoveHit[]
  onClose: (moved: boolean) => void
}) {
  const copy = useSearchMoveCopy()
  const targets = useTargets(agents)
  const [targetId, setTargetId] = useState<null | string>(null)
  const [results, setResults] = useState<null | SearchMoveGroup<SearchMoveOutcome>[]>(null)
  const [undone, setUndone] = useState<Map<string, SearchUndoStatus>>(new Map())
  const [working, setWorking] = useState(false)
  useStore($sessionDotStateById) // a chat starting or ending a turn re-judges the preview
  const target = targets.find(item => targetKey(item) === targetId) ?? null
  const preview = target ? planSearchMove(hits, target, WRITER) : null
  const movable = preview?.flatMap(group => group.items).filter(item => item.verdict === 'move').length ?? 0
  const movedCount = results?.flatMap(group => group.items).filter(item => item.status === 'moved').length ?? 0

  const run = async () => {
    if (!target) {
      return
    }

    setWorking(true)
    setResults(await applySearchMove(hits, target, WRITER))
    setWorking(false)
  }

  const undo = async () => {
    if (!results) {
      return
    }

    setWorking(true)
    setUndone(await undoSearchMove(results, restore))
    setWorking(false)
  }

  const shown: SearchMoveGroup<SearchMoveItemView>[] = results
    ? results.map(group => ({
        ...group,
        items: group.items.map(item => ({ ...item, text: outcomeText(item, undone.get(hitKey(item.hit)), copy) }))
      }))
    : (preview ?? []).map(group => ({
        ...group,
        items: group.items.map(item => ({ ...item, text: verdictText(item.verdict, item.hit, copy) }))
      }))

  return (
    // While moves or their Undo are being written the dialog can't be dismissed (Cancel, the X,
    // Escape, a click outside): closing it would drop the results and Undo of a batch still running.
    <Dialog onOpenChange={open => !open && !working && onClose(Boolean(results))} open>
      <DialogContent className="sm:max-w-lg" data-slot="search-move-dialog">
        <DialogHeader>
          <DialogTitle>{copy.title(hits.length)}</DialogTitle>
        </DialogHeader>
        {!results && (
          <fieldset className="grid gap-1" data-slot="search-move-targets">
            <legend className="portal-search-move-heading mb-1">{copy.destination}</legend>
            {targets.length === 0 && <p className="portal-search-move-meta">{copy.noProjects}</p>}
            {targets.map(item => (
              <label className="portal-search-move-text flex cursor-pointer items-center gap-2" key={targetKey(item)}>
                <input
                  checked={targetId === targetKey(item)}
                  name="search-move-target"
                  onChange={() => setTargetId(targetKey(item))}
                  type="radio"
                />
                <span>{item.project.name}</span>
                <span className="portal-search-move-meta">{item.ownerLabel}</span>
              </label>
            ))}
          </fieldset>
        )}
        <div className="grid max-h-72 gap-3 overflow-y-auto" data-slot="search-move-plan">
          {shown.map(group => (
            <div data-owner={group.ownerLabel} data-slot="search-move-group" key={group.ownerKey}>
              <div className="portal-search-move-heading mb-1">{group.ownerLabel}</div>
              <ul className="grid gap-1">
                {group.items.map(item => (
                  <li
                    className="portal-search-move-text flex items-baseline gap-2"
                    data-slot="search-move-item"
                    data-status={'status' in item ? item.status : item.verdict}
                    key={hitKey(item.hit)}
                  >
                    <span className="min-w-0 truncate">{item.hit.title}</span>
                    <span className="portal-search-move-meta ml-auto shrink-0">{item.text}</span>
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>
        <DialogFooter>
          {results ? (
            <>
              <Button
                disabled={working || movedCount === 0 || undone.size > 0}
                onClick={() => void undo()}
                variant="outline"
              >
                {copy.undo(movedCount)}
              </Button>
              <Button disabled={working} onClick={() => onClose(true)}>
                {copy.done}
              </Button>
            </>
          ) : (
            <>
              <Button disabled={working} onClick={() => onClose(false)} variant="outline">
                {copy.cancel}
              </Button>
              <Button disabled={working || movable === 0} onClick={() => void run()}>
                {working ? copy.moving : copy.confirm(movable)}
              </Button>
            </>
          )}
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}

type SearchMoveItemView = (SearchMoveOutcome | { hit: SearchMoveHit; verdict: SearchMoveVerdict }) & { text: string }
