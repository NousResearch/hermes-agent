import './routines.css'

import { useStore } from '@nanostores/react'
import { useEffect, useRef, useState } from 'react'

import { recoverCronAuth } from '@/app/cron/cron-actions'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { EmptyState } from '@/components/ui/empty-state'
import type { CronJob, SessionInfo } from '@/hermes'
import { useI18n } from '@/i18n'
import { isCronAuthError } from '@/store/cron'
import { notifyError } from '@/store/notifications'
import { $sessionListProfileScope, sidebarProfileForScope } from '@/store/profile'

import { useJobFocus } from '../cron/use-job-focus'
import { Panel } from '../overlays/panel'
import { PageHeader } from '../redesign/page-header'

import { RoutineDetail } from './routine-detail'
import { $heldRoutine } from './routine-held-delete'
import { neighbourInList, routinesInPanelOrder } from './routine-model'
import { RoutineSheet } from './routine-sheet'
import { normalizeRoutineConnectionId, type RoutineSource, useRailRoutineSource } from './routine-source'
import { useRoutinesCopy } from './routines-copy'
import { RoutineGroups } from './routines-panel'
import {
  $routineSelection,
  closeRoutineSheet,
  openRoutineSheet,
  refOf,
  routineKey,
  sameRoutine,
  selectRoutine
} from './routines-store'
import { type HeldDelete, useHeldDelete } from './use-held-delete'
import { type RoutineActions, useRoutineActions } from './use-routine-actions'

interface RoutinesPageProps {
  onClose: () => void
  onOpenSession?: (sessionId: string, session?: SessionInfo) => void
}

const openJob = (job: CronJob) => selectRoutine(refOf(job))

/** The routine the stage shows: null lands on the full-page Routines list (HADESK-265 §6);
 *  selecting a routine opens its full-page detail with a Routines / breadcrumb back to the list. */
function useShownRoutine(source: RoutineSource): CronJob | null {
  const selection = useStore($routineSelection)

  return selection ? (source.jobs.find(job => sameRoutine(job, selection)) ?? null) : null
}

let pendingListReset: ReturnType<typeof setTimeout> | undefined

/** Leaving Routines with a routine or sheet open lands the next visit cleanly on the list. The reset
 *  waits a tick and a mount cancels it: React's development remount check (mount, cleanup, mount)
 *  must not drop a routine or create sheet that a link opened on the way in. */
function useListOnNextVisit() {
  useEffect(() => {
    clearTimeout(pendingListReset)

    return () => {
      pendingListReset = setTimeout(() => {
        selectRoutine(null)
        closeRoutineSheet()
      })
    }
  }, [])
}

/** The rail's Routines destination in the redesign (HADESK-265 §6 / Figma 2663:15525):
 *  full-page Routines list by state on landing, full-page detail with Routines / breadcrumb when
 *  opened, and the shared create/edit sheet. Classic keeps CronView. */
export function RoutinesPage({ onClose, onOpenSession }: RoutinesPageProps) {
  const { t } = useI18n()
  const source = useRailRoutineSource()
  const actions = useRoutineActions(source)
  const held = useHeldDelete(source)
  const shown = useShownRoutine(source)

  // A one-shot "open this routine" (a notification, a sidebar link), by id or name.
  useJobFocus(source.jobs, !source.loading, openJob)

  useListOnNextVisit()

  const create = () => openRoutineSheet({ mode: 'create', profile: null })

  // Delete lands on the next routine in the list (or back to the list), then holds.
  const remove = (job: CronJob) => {
    const next = neighbourInList(routinesInPanelOrder(source.jobs), candidate => sameRoutine(candidate, refOf(job)))
    selectRoutine(next ? refOf(next) : null)
    void held.hold(job)
  }

  return (
    <Panel closeLabel={t.cron.close} contentClassName="routines-page" hideClose onClose={onClose}>
      {/* Keyed by what it shows, so opening a routine starts at its top, not the last one's scroll. */}
      <div className="routines-stage page-stage" data-scrolls="" key={shown ? routineKey(shown) : 'list'}>
        <DeletedBanner held={held} />
        <RoutinesStage
          actions={actions}
          onCreate={create}
          onOpenSession={onOpenSession}
          shown={shown}
          source={source}
        />
      </div>
      <RoutineSheet onDelete={remove} source={source} />
    </Panel>
  )
}

interface RoutinesStageProps {
  source: RoutineSource
  actions: RoutineActions
  shown: CronJob | null
  onCreate: () => void
  onOpenSession?: (sessionId: string, session?: SessionInfo) => void
}

function RoutinesStage({ actions, onCreate, onOpenSession, shown, source }: RoutinesStageProps) {
  const { t } = useI18n()
  const copy = useRoutinesCopy()
  const listProfile = sidebarProfileForScope(useStore($sessionListProfileScope))
  const scopeKey = `${normalizeRoutineConnectionId(source.connectionId) ?? ''}\u0000${listProfile}`
  const scopeKeyRef = useRef(scopeKey)
  scopeKeyRef.current = scopeKey
  const [retrying, setRetrying] = useState<{ mode: 'auth' | 'generic'; scopeKey: string } | null>(null)
  const retryingHere = retrying?.scopeKey === scopeKey ? retrying.mode : null

  useEffect(() => () => { scopeKeyRef.current = '' }, [])

  const newRoutine = (
    <Button onClick={onCreate}>
      <Codicon name="add" />
      {t.cron.newCron}
    </Button>
  )

  const retryLoad = async (authFailed: boolean) => {
    if (retryingHere !== null) {
      return
    }

    const attemptScope = scopeKey
    setRetrying({ mode: authFailed ? 'auth' : 'generic', scopeKey: attemptScope })

    try {
      if (authFailed) {
        const ready = await recoverCronAuth()

        if (!ready || scopeKeyRef.current !== attemptScope) {
          return
        }
      }

      if (scopeKeyRef.current !== attemptScope) {
        return
      }

      await source.refresh()
    } catch (error) {
      if (scopeKeyRef.current === attemptScope) {
        notifyError(error, t.cron.failedLoad)
      }
    } finally {
      setRetrying(current => (current?.scopeKey === attemptScope ? null : current))
    }
  }

  if (shown) {
    return (
      <RoutineDetail
        actions={actions}
        job={shown}
        onBack={() => selectRoutine(null)}
        onOpenSession={onOpenSession}
        source={source}
      />
    )
  }

  if (source.jobs.length === 0 && (Boolean(source.error) || retryingHere !== null)) {
    const authFailed = source.error ? isCronAuthError(source.error) : retryingHere === 'auth'

    return (
      <div className="routines-detail">
        <PageHeader title={t.cron.title} />
        <EmptyState
          action={
            <Button disabled={retryingHere !== null} onClick={() => void retryLoad(authFailed)}>
              {authFailed ? t.prompts.reconnect : t.common.retry}
            </Button>
          }
          description={authFailed ? t.boot.failure.remoteDescription : undefined}
          title={authFailed ? t.boot.failure.remoteTitle : t.cron.failedLoad}
        />
      </div>
    )
  }

  if (!source.loading && source.jobs.length === 0) {
    return (
      <div className="routines-detail">
        <PageHeader title={t.cron.title} />
        <EmptyState action={newRoutine} description={copy.emptyDescription} title={t.cron.emptyTitleNew} />
      </div>
    )
  }

  return (
    <div className="routines-detail">
      <PageHeader actions={newRoutine} description={copy.emptyDescription} title={t.cron.title} />
      <RoutineGroups actions={actions} shown={null} source={source} />
    </div>
  )
}

/** "<name> deleted." with Undo and ×, at the stage's top above the breadcrumb: a change to the list,
 *  not to the routine on screen (rev 1406:24625). It stays until it is answered. */
function DeletedBanner({ held }: { held: HeldDelete }) {
  const { t } = useI18n()
  const copy = useRoutinesCopy()
  const routine = useStore($heldRoutine)

  if (!routine) {
    return null
  }

  return (
    <div className="routines-deleted" role="status">
      <Codicon aria-hidden className="routines-deleted-icon" name="pass" />
      <p>{copy.deleted(routine.name)}</p>
      <Button onClick={() => void held.undo()} size="sm" variant="secondary">
        {copy.actions.undo}
      </Button>
      <Button aria-label={t.common.close} onClick={() => void held.dismiss()} size="icon-sm" variant="ghost">
        <Codicon name="close" />
      </Button>
    </div>
  )
}
