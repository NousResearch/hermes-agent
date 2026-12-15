import { useEffect, useState } from 'react'

import { DiffLines } from '@/components/chat/diff-lines'
import { cn } from '@/lib/utils'
import { $reviewScope, openReview } from '@/store/review'

import type { EvidenceSnapshot } from './preview-evidence'
import type { EvidenceReplayCopy } from './preview-evidence-replay-copy'
import {
  captureEvidenceWorkspace,
  type EvidenceDrift,
  type EvidenceGitReader,
  type EvidencePatch,
  type EvidenceWorkspace,
  formatOmissionRanges,
  loadEvidencePatch,
  omissionRanges,
  workspaceDrift
} from './preview-evidence-replay-model'

export interface EvidenceFrameCopy {
  frameOf: (index: number, total: number) => string
  noFrames: string
  steps: string
}

const clock = (ms: number) => {
  const total = Math.max(0, Math.floor(ms / 1000))

  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, '0')}`
}

const desktopGit = (): EvidenceGitReader | undefined => window.hermesDesktop?.git

/**
 * Frames of a stopped recording with a scrubber, step list and explicit
 * per-frame omission. An omitted frame's image is not rendered; its slot, a
 * scrubber tick and the summary line show where omissions are.
 */
export function EvidenceReplayFrames({
  copy,
  frameCopy,
  omitted,
  onToggleOmit,
  snap
}: {
  copy: EvidenceReplayCopy
  frameCopy: EvidenceFrameCopy
  omitted: ReadonlySet<number>
  onToggleOmit: (index: number) => void
  snap: EvidenceSnapshot
}) {
  const [frameIndex, setFrameIndex] = useState(0)
  const total = snap.frames.length
  const shown = Math.min(frameIndex, Math.max(0, total - 1))
  const frame = snap.frames[shown]
  const isOmitted = omitted.has(shown)
  const ranges = omissionRanges(omitted, total)

  return (
    <div className="flex min-h-0 min-w-0 flex-1 flex-col gap-1.5" data-evidence-frames-column>
      {frame ? (
        <>
          {isOmitted ? (
            <div
              className="flex min-h-0 flex-1 items-center justify-center rounded-md border border-dashed border-border opacity-70"
              data-evidence-omitted-frame={shown}
            >
              {copy.frameOmitted(shown + 1)}
            </div>
          ) : (
            <img
              alt={frameCopy.frameOf(shown + 1, total)}
              className="min-h-0 flex-1 object-contain object-top"
              data-evidence-frame={shown}
              src={frame.dataUrl}
            />
          )}
          <div className="relative">
            <input
              aria-label={frameCopy.frameOf(shown + 1, total)}
              className="w-full"
              max={total - 1}
              min={0}
              onChange={event => setFrameIndex(Number(event.target.value))}
              type="range"
              value={shown}
            />
            {total > 1 ? (
              <div aria-hidden className="pointer-events-none absolute inset-x-0 -bottom-0.5 h-1">
                {[...omitted]
                  .filter(index => index < total)
                  .map(index => (
                    <span
                      className="absolute h-1 w-1 -translate-x-1/2 rounded-full bg-amber-500"
                      data-evidence-omission-tick={index}
                      key={index}
                      style={{ left: `${(index / (total - 1)) * 100}%` }}
                    />
                  ))}
              </div>
            ) : null}
          </div>
          <div className="flex min-w-0 items-center gap-2">
            <span className="min-w-0 flex-1 truncate opacity-70">
              {frameCopy.frameOf(shown + 1, total)} · {clock(frame.at - (snap.startedAt ?? frame.at))}
              {isOmitted ? '' : ` · ${frame.url}`}
            </span>
            <button
              className="shrink-0 rounded-md px-1.5 py-0.5 hover:bg-accent"
              data-evidence-action={isOmitted ? 'restore-frame' : 'omit-frame'}
              onClick={() => onToggleOmit(shown)}
              type="button"
            >
              {isOmitted ? copy.restore : copy.omit}
            </button>
          </div>
          {ranges.length > 0 ? (
            <span className="text-amber-600" data-evidence-omissions={formatOmissionRanges(ranges)}>
              {copy.omittedSummary(formatOmissionRanges(ranges))} · {copy.omissionNote}
            </span>
          ) : null}
        </>
      ) : (
        <span className="opacity-70">{frameCopy.noFrames}</span>
      )}
      {snap.steps.length > 0 ? (
        <ol className="flex max-h-24 shrink-0 flex-wrap gap-1 overflow-auto" data-evidence-steps>
          <li className="px-1.5 py-0.5 font-semibold">{frameCopy.steps}</li>
          {snap.steps.map((step, index) => (
            <li key={`${step.at}-${index}`}>
              <button
                className={cn(
                  'rounded-md border border-border px-1.5 py-0.5 text-left hover:bg-accent',
                  step.frame === shown && 'bg-accent',
                  omitted.has(Math.min(step.frame, total - 1)) && 'border-amber-500'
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
  )
}

type PatchState =
  | { kind: 'loading' }
  | { kind: 'ready'; drift: EvidenceDrift | null; patch: EvidencePatch }
  | { kind: 'unavailable' }

/**
 * The patch the recording was tested against, read locally from the recorded
 * folder (bounded), with a visible warning when HEAD or the uncommitted file
 * set moved since recording started. Reads only.
 */
export function EvidencePatchColumn({
  copy,
  git = desktopGit(),
  workspace
}: {
  copy: EvidenceReplayCopy
  git?: EvidenceGitReader
  workspace: EvidenceWorkspace | null
}) {
  const [state, setState] = useState<PatchState>(() => (workspace ? { kind: 'loading' } : { kind: 'unavailable' }))

  useEffect(() => {
    if (!workspace) {
      setState({ kind: 'unavailable' })

      return
    }

    let alive = true
    setState({ kind: 'loading' })

    void (async () => {
      try {
        const [current, patch] = await Promise.all([
          captureEvidenceWorkspace(git, workspace.cwd),
          loadEvidencePatch(git, workspace)
        ])

        if (alive) {
          setState(patch ? { kind: 'ready', drift: workspaceDrift(workspace, current), patch } : { kind: 'unavailable' })
        }
      } catch {
        if (alive) {
          setState({ kind: 'unavailable' })
        }
      }
    })()

    return () => {
      alive = false
    }
  }, [git, workspace])

  return (
    <div className="flex min-h-0 min-w-0 flex-1 flex-col gap-1.5" data-evidence-patch={state.kind}>
      <div className="flex min-w-0 items-center gap-2">
        <span className="font-semibold">{copy.patchTitle}</span>
        {state.kind === 'ready' ? (
          <span className="min-w-0 truncate opacity-70">
            {state.patch.scope === 'uncommitted' ? copy.patchUncommitted : copy.patchBranch} · {workspace?.cwd}
          </span>
        ) : null}
        {state.kind === 'ready' && workspace ? (
          <button
            className="ml-auto shrink-0 rounded-md px-1.5 py-0.5 hover:bg-accent"
            data-evidence-action="open-review"
            onClick={() => {
              $reviewScope.set(state.patch.scope)
              openReview(workspace.cwd)
            }}
            type="button"
          >
            {copy.openReview}
          </button>
        ) : null}
      </div>
      {state.kind === 'ready' && state.drift ? <EvidenceDriftWarning copy={copy} drift={state.drift} /> : null}
      {state.kind === 'loading' ? <span className="opacity-70">{copy.patchLoading}</span> : null}
      {state.kind === 'unavailable' ? <span className="opacity-70">{copy.patchUnavailable}</span> : null}
      {state.kind === 'ready' ? (
        <div className="flex min-h-0 flex-1 flex-col gap-2 overflow-auto">
          {state.patch.totalFiles === 0 ? <span className="opacity-70">{copy.patchNone}</span> : null}
          {state.patch.files.map(file => (
            <section className="flex flex-col gap-0.5" data-evidence-patch-file={file.path} key={file.path}>
              <span className="truncate font-mono">{file.path}</span>
              <DiffLines text={file.diff} />
              {file.truncatedLines > 0 ? (
                <span className="opacity-60">{copy.fileTruncated(file.truncatedLines)}</span>
              ) : null}
            </section>
          ))}
          {state.patch.totalFiles > state.patch.files.length ? (
            <span className="opacity-70">{copy.patchFilesCapped(state.patch.files.length, state.patch.totalFiles)}</span>
          ) : null}
        </div>
      ) : null}
    </div>
  )
}

export function EvidenceDriftWarning({ copy, drift }: { copy: EvidenceReplayCopy; drift: EvidenceDrift }) {
  const text =
    drift.kind === 'head'
      ? copy.driftHead(drift.recorded, drift.now)
      : drift.kind === 'uncommitted'
        ? copy.driftUncommitted(drift.recorded, drift.now)
        : copy.driftUnknown

  return (
    <div
      className="rounded-md border border-amber-500 bg-amber-500/10 px-2 py-1 text-amber-700 dark:text-amber-400"
      data-evidence-drift={drift.kind}
      role="alert"
    >
      {text}
    </div>
  )
}
