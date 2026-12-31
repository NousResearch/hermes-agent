import { type MouseEvent, type ReactNode, useEffect, useRef, useState } from 'react'

import type { ResolvedOwner } from '@/api/client'
import { openSession } from '@/app/open-session'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { DialogDescription, DialogTitle } from '@/components/ui/dialog'
import { Progress } from '@/components/ui/progress'
import { useI18n } from '@/i18n'
import type { UpdateWaitCopy } from '@/i18n/types_update_wait'
import { AlertCircle } from '@/lib/icons'
import {
  type BackendUpdateOwnerMode,
  type BackendUpdateWaitState,
  formatWaitDuration
} from '@/store/backend-update-wait'
import { $connection } from '@/store/session'
import { usePortalShell } from '@/store/shell-variant'
import { setUpdateOverlayOpen } from '@/store/updates'
import type { UpdateActiveWorkUnit } from '@/types/hermes'

function kindFallbackLabel(kind: string, copy: UpdateWaitCopy): string {
  switch (kind) {
    case 'chat':
    case 'managed':
    case 'session':
      return copy.kindChat
    case 'cron':
      return copy.kindRoutine
    case 'delegation':
      return copy.kindSubagent
    case 'process':
      return copy.kindProcess
    case 'api':
      return copy.kindApi
    case 'deferred':
      return copy.kindDeferred
    case 'mutation':
      return copy.kindMutation
    case 'notice':
      return copy.kindNotice
    default:
      return copy.kindWork
  }
}

/** Side prompts are told apart by the thread they run in, `side-agent-bg_1a2b3c` (`gateway/session_tui_side.py`). */
function sidePromptLabel(unit: UpdateActiveWorkUnit, copy: UpdateWaitCopy): string | null {
  const [, prompt, id] = /^side-agent-(bg|btw|preview)_(\w+)$/.exec(unit.work_id ?? '') ?? []

  switch (prompt) {
    case 'bg':
      return `${copy.kindBackgroundPrompt} ${id}`
    case 'btw':
      return `${copy.kindSideQuestion} ${id}`
    case 'preview':
      return `${copy.kindPreviewRestart} ${id}`
    default:
      return null
  }
}

function workRowTitle(unit: UpdateActiveWorkUnit, copy: UpdateWaitCopy): string {
  return unit.title?.trim() || sidePromptLabel(unit, copy) || kindFallbackLabel(unit.kind, copy)
}

function workRowSubtitle(unit: UpdateActiveWorkUnit, copy: UpdateWaitCopy): string {
  const parts: string[] = []

  // What stopping does depends on the kind of work; without a title of its own, the title already says it.
  if (unit.title?.trim()) {
    parts.push(kindFallbackLabel(unit.kind, copy))
  }

  if (unit.profile && unit.profile !== 'default') {
    parts.push(unit.profile)
  }

  const elapsed = formatWaitDuration(unit.elapsed_s)

  if (elapsed) {
    parts.push(elapsed)
  }

  if (unit.current_tool) {
    parts.push(unit.current_tool)
  } else if (unit.model) {
    parts.push(unit.model)
  }

  return parts.join(' · ')
}

function openWorkUnitSession(
  unit: UpdateActiveWorkUnit,
  owner?: ResolvedOwner | null,
  ownerMode?: BackendUpdateOwnerMode
): void {
  if (!unit.session_id) {
    return
  }

  setUpdateOverlayOpen(false)
  const conn = $connection.get()
  const connectionId = owner?.connectionId ?? conn?.connectionId ?? null
  const mode = ownerMode ?? conn?.mode

  const ownerRoute =
    connectionId && mode
      ? { connectionId, mode, profile: unit.profile || 'default' }
      : undefined

  openSession(
    unit.session_id,
    to => {
      window.location.hash = `#${to}`
    },
    'in-place',
    { ownerRoute, workspaceMode: 'sessions' }
  )
}

function ActiveWorkList({
  embedded = false,
  items,
  owner,
  ownerMode
}: {
  embedded?: boolean
  items: readonly UpdateActiveWorkUnit[]
  owner?: ResolvedOwner | null
  ownerMode?: BackendUpdateOwnerMode
}) {
  const { t } = useI18n()
  const w = t.updates.wait

  if (items.length === 0) {
    return null
  }

  const listClass = embedded
    ? 'grid min-w-0 grid-cols-[minmax(0,1fr)] max-h-56 divide-y divide-ds-warning/20 overflow-y-auto border-t border-ds-warning/20 pt-1 text-left'
    : 'grid min-w-0 grid-cols-[minmax(0,1fr)] max-h-56 divide-y divide-border/50 overflow-y-auto rounded-lg border border-border/70 bg-muted/30 px-2.5 text-left'

  return (
    <ul className={listClass} data-testid="backend-update-active-work">
      {items.map((unit, index) => {
        const title = workRowTitle(unit, w)
        const subtitle = workRowSubtitle(unit, w)
        const canOpen = Boolean(unit.session_id)

        return (
          <li
            className="flex min-w-0 items-center justify-between gap-2 py-2"
            key={`${unit.kind}:${unit.profile ?? ''}:${unit.work_id ?? unit.session_key ?? unit.session_id ?? unit.job_id ?? index}`}
          >
            <div className="min-w-0 flex-1">
              <div className="flex min-w-0 items-center gap-1.5">
                <span className="min-w-0 truncate text-xs font-medium text-foreground" title={title}>
                  {title}
                </span>
                {unit.waiting_for_user && (
                  <span className="shrink-0 rounded bg-ds-warning/15 px-1.5 py-0.5 text-[10px] font-medium text-ds-warning">
                    {w.waitingForAnswer}
                  </span>
                )}
              </div>
              {subtitle && <p className="truncate text-[11px] text-muted-foreground">{subtitle}</p>}
            </div>
            {canOpen && (
              <Button
                className="h-7 shrink-0 px-2 text-xs"
                onClick={() => openWorkUnitSession(unit, owner, ownerMode)}
                size="sm"
                type="button"
                variant={unit.waiting_for_user ? 'default' : 'secondary'}
              >
                {w.openChat}
              </Button>
            )}
          </li>
        )
      })}
    </ul>
  )
}

/** How long the confirm step is on screen before a pointer can confirm it. */
const CONFIRM_READY_MS = 500

function ForceConfirmBlock({
  body,
  count,
  embedded = false,
  forcing,
  onCancel,
  onConfirm
}: {
  body?: string
  count: number
  embedded?: boolean
  forcing: boolean
  onCancel: () => void
  onConfirm: () => void
}) {
  const { t } = useI18n()
  const w = t.updates.wait
  const boxClass = embedded
    ? 'grid min-w-0 grid-cols-[minmax(0,1fr)] gap-2.5 border-t border-destructive/30 pt-2.5 text-left'
    : 'grid min-w-0 grid-cols-[minmax(0,1fr)] gap-2.5 rounded-lg border border-destructive/40 bg-destructive/10 p-3 text-left'
  const box = useRef<HTMLDivElement>(null)
  const [shownAt] = useState(() => performance.now())

  useEffect(() => {
    // It opens at the end of the notice, where a short window's pinned buttons would cover its own.
    box.current?.scrollIntoView({ block: 'nearest' })
  }, [])

  // That scroll can put the confirm button under the pointer that opened this. A double-click counts as
  // one whatever its speed in the system settings; two single clicks are told apart by time. Neither
  // applies to a click from the keyboard or assistive technology, which has detail 0.
  const handleConfirm = ({ detail }: MouseEvent) => {
    if (detail > 1 || (detail === 1 && performance.now() - shownAt < CONFIRM_READY_MS)) {
      return
    }

    onConfirm()
  }

  return (
    <div className={boxClass} data-testid="backend-update-force-confirm" ref={box}>
      <p className="text-xs font-semibold text-foreground">{w.forceConfirmTitle}</p>
      <p className="text-xs leading-relaxed text-muted-foreground">{body ?? w.forceConfirmBody(Math.max(1, count))}</p>
      <div className="flex flex-wrap justify-end gap-2">
        <Button disabled={forcing} onClick={onCancel} size="sm" type="button" variant="secondary">
          {/* Nothing waits yet on this device: its dialog goes back to the choice. */}
          {body ? t.common.back : w.keepWaiting}
        </Button>
        <Button disabled={forcing} onClick={handleConfirm} size="sm" type="button" variant="destructive">
          {forcing ? w.forcing : w.forceConfirmAction}
        </Button>
      </div>
    </div>
  )
}

/** What is running, and what this update does about it. */
export function ActiveWorkNotice({
  body,
  children,
  items,
  owner,
  ownerMode
}: {
  body: string
  children?: ReactNode
  items: readonly UpdateActiveWorkUnit[]
  owner?: ResolvedOwner | null
  ownerMode?: BackendUpdateOwnerMode
}) {
  const { t } = useI18n()

  return (
    <div
      className="grid min-w-0 grid-cols-[minmax(0,1fr)] gap-2.5 rounded-lg border border-ds-warning/40 bg-ds-warning/10 p-3 text-left"
      data-testid="backend-update-preflight"
    >
      <div className="flex items-start gap-2">
        <AlertCircle className="mt-0.5 size-4 shrink-0 text-ds-warning" />
        <div className="min-w-0 flex-1">
          <p className="text-xs font-semibold text-foreground">{t.updates.wait.preflightHeading(items.length)}</p>
          <p className="mt-0.5 text-xs leading-relaxed text-muted-foreground">{body}</p>
        </div>
      </div>

      <ActiveWorkList embedded items={items} owner={owner} ownerMode={ownerMode} />

      {children}
    </div>
  )
}

export function BackendUpdatePreflightNotice({
  body,
  error,
  forceBody,
  forcing,
  items,
  loading = false,
  onForceUpdate,
  onRetry,
  owner,
  ownerMode
}: {
  /** What waiting does, when it is not a remote backend's update. */
  body?: string
  error?: string | null
  /** What stopping the work does, likewise. */
  forceBody?: string
  forcing: boolean
  items: readonly UpdateActiveWorkUnit[]
  loading?: boolean
  onForceUpdate: () => void
  onRetry?: () => void
  owner?: ResolvedOwner | null
  ownerMode?: BackendUpdateOwnerMode
}) {
  const { t } = useI18n()
  const w = t.updates.wait
  const [confirmForce, setConfirmForce] = useState(false)

  if (error) {
    return (
      <div
        className="grid min-w-0 grid-cols-[minmax(0,1fr)] gap-2.5 rounded-lg border border-ds-warning/40 bg-ds-warning/10 p-3 text-left"
        data-testid="backend-update-preflight-error"
        role="alert"
      >
        <div className="flex items-start gap-2">
          <AlertCircle className="mt-0.5 size-4 shrink-0 text-ds-warning" />
          <div className="min-w-0 flex-1">
            <p className="text-xs font-semibold text-foreground">{w.preflightErrorHeading}</p>
            <p className="mt-0.5 break-words text-xs leading-relaxed text-muted-foreground">{error}</p>
          </div>
        </div>
        {onRetry && (
          <div className="flex justify-end">
            <Button onClick={onRetry} size="sm" type="button" variant="secondary">
              {w.retryCheck}
            </Button>
          </div>
        )}
      </div>
    )
  }

  if (items.length === 0) {
    return null
  }

  return (
    <ActiveWorkNotice body={body ?? w.preflightBody} items={items} owner={owner} ownerMode={ownerMode}>
      {confirmForce ? (
        <ForceConfirmBlock
          body={forceBody}
          count={items.length}
          embedded
          forcing={forcing || loading}
          onCancel={() => setConfirmForce(false)}
          onConfirm={onForceUpdate}
        />
      ) : (
        <div className="flex justify-end">
          <Button
            className="h-auto px-0 text-xs text-muted-foreground hover:text-destructive"
            disabled={forcing || loading}
            onClick={() => setConfirmForce(true)}
            size="sm"
            type="button"
            variant="text"
          >
            {w.forceAction}
          </Button>
        </div>
      )}
    </ActiveWorkNotice>
  )
}

function WaitingActions({
  count,
  onCancel,
  onContinueInBackground,
  onForce,
  wait
}: {
  count: number
  onCancel: () => void
  onContinueInBackground: () => void
  onForce: () => void
  wait: BackendUpdateWaitState
}) {
  const { t } = useI18n()
  const w = t.updates.wait
  const portal = usePortalShell()
  const [confirmForce, setConfirmForce] = useState(false)

  if (confirmForce) {
    return (
      <ForceConfirmBlock
        count={count}
        forcing={wait.forcing}
        onCancel={() => setConfirmForce(false)}
        onConfirm={onForce}
      />
    )
  }

  if (portal) {
    return (
      <div className="discovery-welcome-actions">
        <Button
          className="me-auto text-xs text-muted-foreground hover:text-destructive"
          disabled={wait.cancelling || wait.forcing}
          onClick={() => setConfirmForce(true)}
          size="sm"
          type="button"
          variant="text"
        >
          {wait.forcing ? w.forcing : w.forceAction}
        </Button>
        {wait.canCancel && (
          <Button
            className="discovery-welcome-action"
            disabled={wait.cancelling || wait.forcing}
            onClick={onCancel}
            type="button"
            variant="secondary"
          >
            {wait.cancelling ? w.cancelling : w.cancelUpdate}
          </Button>
        )}
        <Button className="discovery-welcome-action" onClick={onContinueInBackground} type="button">
          {w.continueInBackground}
        </Button>
      </div>
    )
  }

  return (
    <div className="grid gap-2">
      <Button className="font-semibold" onClick={onContinueInBackground} size="lg" type="button">
        {w.continueInBackground}
      </Button>
      {wait.canCancel && (
        <Button
          className="font-medium"
          disabled={wait.cancelling || wait.forcing}
          onClick={onCancel}
          type="button"
          variant="secondary"
        >
          {wait.cancelling ? w.cancelling : w.cancelUpdate}
        </Button>
      )}
      <Button
        className="text-xs text-muted-foreground hover:text-destructive"
        disabled={wait.cancelling || wait.forcing}
        onClick={() => setConfirmForce(true)}
        size="sm"
        type="button"
        variant="text"
      >
        {wait.forcing ? w.forcing : w.forceAction}
      </Button>
    </div>
  )
}

export function BackendUpdateWaitingView({
  onCancel,
  onContinueInBackground,
  onForce,
  wait
}: {
  onCancel: () => void
  onContinueInBackground: () => void
  onForce: () => void
  wait: BackendUpdateWaitState
}) {
  const { t } = useI18n()
  const w = t.updates.wait
  const portal = usePortalShell()

  const remaining = formatWaitDuration(wait.waitRemainingS)
  const count = wait.activeWork.length

  const content = (
    <>
      <div className={portal ? 'discovery-welcome-heading' : 'flex flex-col items-center gap-2 text-center'}>
        {!portal && <Codicon aria-hidden className="size-8 animate-spin text-muted-foreground" name="loading" />}
        <DialogTitle className={portal ? 'discovery-welcome-title' : 'text-center text-xl'}>
          {w.waitingTitle}
        </DialogTitle>
        <DialogDescription
          className={portal ? 'discovery-welcome-subtitle' : 'text-center text-sm'}
          data-tone={portal ? 'regular' : undefined}
        >
          {w.waitingBody}
        </DialogDescription>
        {remaining && <p className="text-xs text-muted-foreground">{w.waitingCountdown(remaining)}</p>}
      </div>

      <ActiveWorkList items={wait.activeWork} owner={wait.owner} ownerMode={wait.ownerMode} />

      <div className={portal ? 'updates-portal-progress' : ''}>
        <Progress aria-label={w.waitingTitle} indeterminate value={0} />
      </div>

      {wait.cancelError && (
        <p className="text-center text-xs text-ds-warning" role="status">
          {wait.cancelError}
        </p>
      )}

      <WaitingActions
        count={count}
        onCancel={onCancel}
        onContinueInBackground={onContinueInBackground}
        onForce={onForce}
        wait={wait}
      />
    </>
  )

  if (portal) {
    return <div className="discovery-welcome updates-portal">{content}</div>
  }

  return <div className="grid min-w-0 grid-cols-[minmax(0,1fr)] gap-4 px-6 pb-6 pt-7">{content}</div>
}
