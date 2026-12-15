import { useStore } from '@nanostores/react'
import { useEffect, useRef, useState } from 'react'

import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { $parkedTreePanes } from '@/components/pane-shell/tree/parked-panes'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'
import { PREVIEW_TILE_PREFIX } from '@/store/preview-explicit'
import { $currentCwd } from '@/store/session'

import {
  createEvidenceRecorder,
  EVIDENCE_LIMITS,
  type EvidenceGuest,
  type EvidenceRecorder,
  type EvidenceSnapshot
} from './preview-evidence'

interface EvidenceWebview {
  executeJavaScript?: (code: string) => Promise<unknown>
  getURL?: () => string
  getWebContentsId?: () => number
}

/** The selected tab's webview as an evidence source: full-viewport capture
 *  through the same bridge comment crops use (it fails closed on a gone or
 *  empty guest), page checks via the webview's own script runner. Null while
 *  no live guest is mounted. */
export function createPreviewEvidenceGuest(webview: EvidenceWebview | null): EvidenceGuest | null {
  const execute = webview?.executeJavaScript

  if (!webview || !execute || !window.hermesDesktop?.capturePreview) {
    return null
  }

  return {
    capture: async () => {
      const webContentsId = webview.getWebContentsId?.()

      if (typeof webContentsId !== 'number') {
        throw new Error('preview guest has no webContents')
      }

      const dataUrl = await window.hermesDesktop.capturePreview?.({ webContentsId })

      if (!dataUrl) {
        throw new Error('preview capture is unavailable')
      }

      return dataUrl
    },
    inspect: code => execute.call(webview, code),
    url: () => {
      try {
        return webview.getURL?.() || ''
      } catch {
        return ''
      }
    }
  }
}

/** HEAD of the workspace the tab is tested against, plus uncommitted paths.
 *  Null when the workspace is not a local git repo: the replay says so
 *  instead of guessing. */
async function resolveEvidenceRevision(cwd: string): Promise<null | string> {
  const git = window.hermesDesktop?.git

  if (!cwd || !git?.review?.revParse) {
    return null
  }

  try {
    const [sha, status] = await Promise.all([git.review.revParse(cwd, 'HEAD'), git.repoStatus?.(cwd) ?? null])

    if (!sha) {
      return null
    }

    const short = sha.slice(0, 12)

    return status && status.changed > 0 ? `${short} +${status.changed} uncommitted` : short
  } catch {
    return null
  }
}

const clock = (ms: number) => {
  const total = Math.max(0, Math.floor(ms / 1000))

  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, '0')}`
}

/**
 * Evidence walkthrough for the selected Browser tab: start, a visible
 * recording indicator, step markers, stop or cancel, then a local replay with
 * the revision. Only the selected tab records: hiding or parking it stops the
 * recording, and unmounting (tab closed) discards it.
 */
export function PreviewEvidencePanel({ guest, tabId }: { guest: () => EvidenceGuest | null; tabId?: string }) {
  const { t } = useI18n()
  const copy = t.preview.web.evidence
  const cwd = useStore($currentCwd)
  const recorderRef = useRef<EvidenceRecorder | null>(null)
  const [snap, setSnap] = useState<EvidenceSnapshot | null>(null)
  const [stepLabel, setStepLabel] = useState('')
  const [frameIndex, setFrameIndex] = useState(0)
  const [now, setNow] = useState(() => Date.now())
  const live = snap?.status === 'recording' || snap?.status === 'paused'
  const paneVisible = usePaneVisible()
  const parkedPanes = useStore($parkedTreePanes)
  const selected = paneVisible && !(tabId && parkedPanes.has(`${PREVIEW_TILE_PREFIX}:${tabId}`))

  useEffect(() => () => recorderRef.current?.cancel(), [])

  useEffect(() => {
    if (!selected) {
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
    const target = guest()

    if (!target) {
      return
    }

    recorderRef.current?.cancel()
    const recorder = createEvidenceRecorder({ guest: target, onChange: setSnap })
    recorderRef.current = recorder
    setFrameIndex(0)
    setStepLabel('')
    recorder.start(await resolveEvidenceRevision(cwd))
  }

  const discard = () => {
    recorderRef.current?.cancel()
    recorderRef.current = null
    setSnap(null)
  }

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
          onClick={() => void start()}
          type="button"
        >
          <span aria-hidden className="size-2 rounded-full bg-red-500" />
          {copy.start}
        </button>
      </div>
    )
  }

  if (live) {
    const elapsed = clock(now - (snap.startedAt ?? now))

    return (
      <div
        className="absolute inset-x-0 top-0 z-20 flex flex-col gap-1 border-b-2 border-red-500 bg-background px-3 py-1.5 text-xs shadow-md"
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
              snap.status === 'paused' ? 'bg-amber-500' : 'animate-pulse bg-red-500'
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
            className="shrink-0 rounded-md px-1.5 py-0.5 text-red-500 hover:bg-accent"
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

  const total = snap.frames.length
  const shown = Math.min(frameIndex, Math.max(0, total - 1))
  const frame = snap.frames[shown]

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
        {snap.heldBack > 0 ? <span className="text-amber-600">{copy.heldBack(snap.heldBack)}</span> : null}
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
            className="rounded-md px-2 py-0.5 text-red-500 hover:bg-accent"
            data-evidence-action="discard"
            onClick={discard}
            type="button"
          >
            {copy.discard}
          </button>
        </span>
      </div>
      <div className="flex min-h-0 flex-1 flex-col gap-2">
        <div className="flex min-h-0 min-w-0 flex-1 flex-col gap-1.5">
          {frame ? (
            <>
              <img
                alt={copy.frameOf(shown + 1, total)}
                className="min-h-0 flex-1 object-contain object-top"
                data-evidence-frame={shown}
                src={frame.dataUrl}
              />
              <input
                aria-label={copy.frameOf(shown + 1, total)}
                max={total - 1}
                min={0}
                onChange={event => setFrameIndex(Number(event.target.value))}
                type="range"
                value={shown}
              />
              <span className="truncate opacity-70">
                {copy.frameOf(shown + 1, total)} · {clock(frame.at - (snap.startedAt ?? frame.at))} · {frame.url}
              </span>
            </>
          ) : (
            <span className="opacity-70">{copy.noFrames}</span>
          )}
        </div>
        {snap.steps.length > 0 ? (
          <ol className="flex max-h-24 shrink-0 flex-wrap gap-1 overflow-auto" data-evidence-steps>
            <li className="px-1.5 py-0.5 font-semibold">{copy.steps}</li>
            {snap.steps.map((step, index) => (
              <li key={`${step.at}-${index}`}>
                <button
                  className={cn(
                    'rounded-md border border-border px-1.5 py-0.5 text-left hover:bg-accent',
                    step.frame === shown && 'bg-accent'
                  )}
                  disabled={total === 0}
                  onClick={() => setFrameIndex(Math.min(step.frame, total - 1))}
                  type="button"
                >
                  {index + 1}. {step.label}
                </button>
              </li>
            ))}
          </ol>
        ) : null}
      </div>
    </div>
  )
}
