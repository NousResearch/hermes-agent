import { useStore } from '@nanostores/react'
import { useEffect, useRef, useState } from 'react'

import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { $parkedTreePanes } from '@/components/pane-shell/tree/parked-panes'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'
import { PREVIEW_TILE_PREFIX } from '@/store/preview-explicit'
import { currentSessionId } from '@/store/preview-ownership'
import { $currentCwd, $selectedStoredSessionId, $workspaceCwdOwner } from '@/store/session'
import { $sessionStates, $sessionTiles, storedSessionCwd } from '@/store/session-states'

import { type PreviewDriveGuest, runPreviewGuestScript, withPreviewDeadline } from './preview-drive-channels'
import {
  createEvidenceRecorder,
  EVIDENCE_LIMITS,
  type EvidenceGuest,
  type EvidenceRecorder,
  type EvidenceSnapshot
} from './preview-evidence'
import { EvidencePatchColumn, EvidenceReplayFrames } from './preview-evidence-replay'
import {
  captureEvidenceWorkspace,
  type EvidenceWorkspace,
  workspaceRevisionLabel
} from './preview-evidence-replay-model'

/** Rejects once `signal` aborts, so a hung bridge call cannot outlive its deadline. */
function untilAborted<T>(work: Promise<T>, signal: AbortSignal): Promise<T> {
  signal.throwIfAborted()
  const aborted = Promise.withResolvers<never>()
  const onAbort = () => aborted.reject(signal.reason)
  signal.addEventListener('abort', onAbort, { once: true })

  return Promise.race([work, aborted.promise]).finally(() => signal.removeEventListener('abort', onAbort))
}

/** The selected tab's webview as an evidence source: full-viewport capture
 *  through the same bridge comment crops use (it fails closed on a gone or
 *  empty guest), page checks through the shared guest script runner. Every
 *  page read and capture is bounded by the page-read deadline and ends with
 *  `lifetime` (the recording), so a page that stops answering fails the
 *  frame instead of wedging the recorder. Null while no live guest is mounted. */
export function createPreviewEvidenceGuest(
  webview: PreviewDriveGuest | null,
  lifetime?: AbortSignal
): EvidenceGuest | null {
  if (!webview?.executeJavaScript || !window.hermesDesktop?.capturePreview) {
    return null
  }

  return {
    capture: () =>
      withPreviewDeadline(async signal => {
        const webContentsId = webview.getWebContentsId?.()

        if (typeof webContentsId !== 'number') {
          throw new Error('preview guest has no webContents')
        }

        const dataUrl = await untilAborted(
          Promise.resolve(window.hermesDesktop.capturePreview?.({ webContentsId })),
          signal
        )

        if (!dataUrl) {
          throw new Error('preview capture is unavailable')
        }

        return dataUrl
      }, lifetime),
    inspect: code => withPreviewDeadline(signal => runPreviewGuestScript(webview, code, signal), lifetime),
    url: () => {
      try {
        return (webview as { getURL?: () => string }).getURL?.() || ''
      } catch {
        return ''
      }
    }
  }
}

/** The folder a tab's replay names: its OWNER chat's workspace (an open
 *  tile's live cwd, the primary chat's confirmed cwd, else its loaded row),
 *  never another chat's. '' when the owner's folder is unknown, so the replay
 *  says the revision is unknown instead of naming a different repository. */
export function evidenceWorkspaceCwd(ownerSessionId: null | string | undefined): string {
  const owner = currentSessionId(ownerSessionId)
  const selected = $selectedStoredSessionId.get() ?? null
  const currentCwd = $currentCwd.get().trim()
  const primaryOwnsCwd = Boolean(currentCwd) && ($workspaceCwdOwner.get() ?? null) === selected

  if (!owner) {
    // An unowned tab is a fresh draft's: only the draft's own folder applies.
    return selected === null && primaryOwnsCwd ? currentCwd : ''
  }

  const runtimeId = $sessionTiles.get().find(tile => tile.storedSessionId === owner)?.runtimeId

  if (runtimeId) {
    return storedSessionCwd(owner, $sessionStates.get()[runtimeId]?.cwd)
  }

  return owner === selected && primaryOwnsCwd ? currentCwd : storedSessionCwd(owner, undefined)
}

const clock = (ms: number) => {
  const total = Math.max(0, Math.floor(ms / 1000))

  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, '0')}`
}

/**
 * Evidence walkthrough for the selected Browser tab: start, a visible
 * recording indicator, step markers, stop or cancel, then a local replay with
 * the revision. Only the selected tab records: hiding or parking it stops the
 * recording, and unmounting (tab closed) discards it. A start still reading
 * the workspace is dropped by hide, discard, unmount, a newer start or a
 * change of tab, so it never begins recording after the user left.
 */
export function PreviewEvidencePanel({
  guest,
  sessionId,
  tabId
}: {
  guest: (lifetime: AbortSignal) => EvidenceGuest | null
  /** The chat that owns the tab: the replay records ITS workspace. */
  sessionId?: string
  tabId?: string
}) {
  const { t } = useI18n()
  const copy = t.preview.web.evidence
  const recorderRef = useRef<EvidenceRecorder | null>(null)
  const lifetimeRef = useRef<AbortController | null>(null)
  // Bumped by every start and every invalidation: a start whose workspace read
  // resolves under an older value is stale and must not record.
  const startTokenRef = useRef(0)
  const [snap, setSnap] = useState<EvidenceSnapshot | null>(null)
  const [starting, setStarting] = useState(false)
  const [stepLabel, setStepLabel] = useState('')
  const [workspace, setWorkspace] = useState<EvidenceWorkspace | null>(null)
  const [omitted, setOmitted] = useState<ReadonlySet<number>>(() => new Set())
  const [now, setNow] = useState(() => Date.now())
  const live = snap?.status === 'recording' || snap?.status === 'paused'
  const paneVisible = usePaneVisible()
  const parkedPanes = useStore($parkedTreePanes)
  const selected = paneVisible && !(tabId && parkedPanes.has(`${PREVIEW_TILE_PREFIX}:${tabId}`))

  const endLifetime = () => {
    lifetimeRef.current?.abort()
    lifetimeRef.current = null
  }

  /** Drop a start still reading the workspace (it never began recording). */
  const invalidateStart = () => {
    startTokenRef.current++
    setStarting(false)

    if (recorderRef.current?.snapshot().status === 'idle') {
      recorderRef.current = null
      endLifetime()
    }
  }

  useEffect(
    () => () => {
      startTokenRef.current++
      recorderRef.current?.cancel()
      lifetimeRef.current?.abort()
    },
    []
  )

  // A different tab or owner is a different walkthrough: drop a pending start.
  useEffect(() => () => invalidateStart(), [tabId, sessionId])

  useEffect(() => {
    if (!selected) {
      invalidateStart()
      recorderRef.current?.stop('left-tab')
    }
  }, [selected])

  useEffect(() => {
    const recorder = recorderRef.current

    if (!live || !recorder) {
      return
    }

    void recorder.tick()

    const timer = window.setInterval(() => {
      setNow(Date.now())
      void recorder.tick()
    }, EVIDENCE_LIMITS.intervalMs)

    return () => window.clearInterval(timer)
  }, [live])

  const start = async () => {
    const token = ++startTokenRef.current
    recorderRef.current?.cancel()
    recorderRef.current = null
    endLifetime()
    const lifetime = new AbortController()
    const target = guest(lifetime.signal)

    if (!target) {
      setStarting(false)

      return
    }

    lifetimeRef.current = lifetime

    const recorder = createEvidenceRecorder({
      guest: target,
      onChange: next => {
        if (recorderRef.current !== recorder) {
          return
        }

        // A recording that ended (stop, limit, cancel) releases its page reads.
        if (next.status !== 'recording' && next.status !== 'paused' && lifetimeRef.current === lifetime) {
          endLifetime()
        }

        setSnap(next)
      }
    })

    recorderRef.current = recorder
    setStarting(true)
    setOmitted(new Set())
    setStepLabel('')
    // The folder, HEAD and uncommitted files the tab is tested against, so the
    // replay can show that patch and warn when the workspace moves after.
    const captured = await captureEvidenceWorkspace(window.hermesDesktop?.git, evidenceWorkspaceCwd(sessionId))

    if (token !== startTokenRef.current || recorderRef.current !== recorder) {
      return
    }

    setStarting(false)
    setWorkspace(captured)
    recorder.start(captured ? workspaceRevisionLabel(captured) : null)
  }

  const discard = () => {
    startTokenRef.current++
    setStarting(false)
    recorderRef.current?.cancel()
    recorderRef.current = null
    endLifetime()
    setSnap(null)
    setWorkspace(null)
    setOmitted(new Set())
  }

  const toggleOmit = (index: number) =>
    setOmitted(previous => {
      const next = new Set(previous)

      if (!next.delete(index)) {
        next.add(index)
      }

      return next
    })

  const markStep = () => {
    if (recorderRef.current?.mark(stepLabel)) {
      setStepLabel('')
    }
  }

  if (!snap || snap.status === 'idle' || snap.status === 'discarded') {
    return (
      <div className="pointer-events-none absolute bottom-3 left-3 z-10" data-slot="preview-evidence">
        <button
          aria-label={copy.startHint}
          className="pointer-events-auto flex items-center gap-1.5 rounded-full border border-border bg-background px-2.5 py-1 text-xs font-medium shadow-md hover:bg-accent"
          data-evidence-action="start"
          data-evidence-starting={starting || undefined}
          disabled={starting}
          onClick={() => void start()}
          type="button"
        >
          <span aria-hidden className="size-2 rounded-full bg-ds-danger" />
          {copy.start}
        </button>
      </div>
    )
  }

  if (live) {
    const elapsed = clock(now - (snap.startedAt ?? now))

    return (
      <div
        className="absolute inset-x-0 top-0 z-20 flex flex-col gap-1 border-b-2 border-ds-danger bg-background px-3 py-1.5 text-xs shadow-md"
        data-evidence-frames={snap.frames.length}
        data-evidence-status={snap.status}
        data-slot="preview-evidence"
        role="status"
      >
        <div className="flex min-w-0 items-center gap-2">
          <span
            aria-hidden
            className={cn(
              'size-2.5 shrink-0 rounded-full',
              snap.status === 'paused' ? 'bg-ds-warning' : 'animate-pulse bg-ds-danger'
            )}
          />
          <span className="min-w-0 flex-1 font-semibold" data-evidence-indicator>
            {snap.status === 'paused' ? copy.paused : copy.recording(elapsed, snap.frames.length)}
          </span>
          <button
            className="shrink-0 rounded-md px-1.5 py-0.5 font-semibold hover:bg-accent"
            data-evidence-action="stop"
            onClick={() => recorderRef.current?.stop()}
            type="button"
          >
            {copy.stop}
          </button>
          <button
            className="shrink-0 rounded-md px-1.5 py-0.5 text-ds-danger hover:bg-accent"
            data-evidence-action="cancel"
            onClick={discard}
            type="button"
          >
            {copy.cancel}
          </button>
        </div>
        <div className="flex min-w-0 items-center gap-2">
          <span className="shrink-0 opacity-60">{copy.localOnly}</span>
          <input
            aria-label={copy.stepPlaceholder}
            className="h-6 min-w-0 flex-1 rounded-md border border-border bg-transparent px-1.5"
            maxLength={EVIDENCE_LIMITS.maxStepLabel}
            onChange={event => setStepLabel(event.target.value)}
            onKeyDown={event => {
              if (event.key === 'Enter') {
                event.preventDefault()
                markStep()
              }
            }}
            placeholder={copy.stepPlaceholder}
            value={stepLabel}
          />
          <button
            className="shrink-0 rounded-md px-1.5 py-0.5 hover:bg-accent"
            data-evidence-action="mark"
            onClick={markStep}
            type="button"
          >
            {copy.markStep}
          </button>
        </div>
      </div>
    )
  }

  return (
    <div
      className="absolute inset-0 z-20 flex flex-col gap-2 overflow-hidden bg-background p-3 text-xs"
      data-evidence-status="stopped"
      data-slot="preview-evidence"
    >
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        <span className="text-sm font-semibold">{copy.replayTitle}</span>
        <span className="font-mono" data-evidence-revision>
          {snap.revision ? copy.revision(snap.revision) : copy.revisionUnknown}
        </span>
        <span className="opacity-70">{snap.endReason ? copy.ended(snap.endReason) : null}</span>
        {snap.heldBack > 0 ? <span className="text-ds-warning">{copy.heldBack(snap.heldBack)}</span> : null}
        <span className="opacity-60">{copy.localOnly}</span>
        <span className="ml-auto flex gap-1">
          <button
            className="rounded-md px-2 py-0.5 hover:bg-accent"
            data-evidence-action="again"
            onClick={() => void start()}
            type="button"
          >
            {copy.recordAgain}
          </button>
          <button
            className="rounded-md px-2 py-0.5 text-ds-danger hover:bg-accent"
            data-evidence-action="discard"
            onClick={discard}
            type="button"
          >
            {copy.discard}
          </button>
        </span>
      </div>
      <div className="flex min-h-0 flex-1 flex-wrap gap-3 overflow-auto" data-evidence-replay-beside>
        <div className="flex min-h-48 min-w-64 flex-1 basis-1/2 flex-col">
          <EvidenceReplayFrames
            copy={copy}
            key={snap.startedAt ?? 0}
            omitted={omitted}
            onToggleOmit={toggleOmit}
            snap={snap}
          />
        </div>
        <div className="flex min-h-48 min-w-64 flex-1 basis-1/2 flex-col border-border border-l pl-3">
          <EvidencePatchColumn copy={copy} workspace={workspace} />
        </div>
      </div>
    </div>
  )
}
