import type { ReactNode } from 'react'

import { ConfirmDialog } from '@/components/ui/confirm-dialog'
import type { CronRunManifest, CronRunPreview } from '@/hermes'

import { routineTitle } from './routine-model'
import { useAgentLabel } from './routine-parts'
import { type RoutinesCopy, useRoutinesCopy } from './routines-copy'
import type { RoutineActions } from './use-routine-actions'

function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="routines-review-row" data-slot="run-review-row">
      <dt>{label}</dt>
      <dd>{children}</dd>
    </div>
  )
}

function toolsLine(manifest: CronRunManifest, copy: RoutinesCopy['runReview']): string {
  if (manifest.acting_toolsets === null) {
    return copy.everyTool
  }

  return manifest.acting_toolsets.length ? manifest.acting_toolsets.join(', ') : copy.noTools
}

function comparisonLine(preview: CronRunPreview, copy: RoutinesCopy['runReview']): null | string {
  if (preview.matches_last_scheduled === null) {
    return null
  }

  return preview.matches_last_scheduled ? copy.sameAsScheduled : copy.changedSinceScheduled
}

function ManifestRows({ manifest, preview }: { manifest: CronRunManifest; preview: CronRunPreview }) {
  const copy = useRoutinesCopy()
  const words = copy.runReview
  const agentLabel = useAgentLabel()
  const model = [manifest.model, manifest.provider].filter(Boolean).join(' · ')
  const compare = comparisonLine(preview, words)

  return (
    <>
      <dl className="my-1">
        <Row label={words.agent}>{agentLabel(manifest.profile)}</Row>
        <Row label={words.sendsTo}>
          {manifest.delivery.length ? manifest.delivery.map(line => <div key={line}>{line}</div>) : copy.keptInRuns}
        </Row>
        {!manifest.no_agent && <Row label={words.canChange}>{toolsLine(manifest, words)}</Row>}
        {manifest.script && <Row label={words.script}>{manifest.script}</Row>}
        {manifest.workdir && <Row label={words.folder}>{manifest.workdir}</Row>}
        {model && <Row label={copy.model}>{model}</Row>}
      </dl>
      {compare && <p className="routines-field-note">{compare}</p>}
    </>
  )
}

/** Run now's review (TIME-003): what one real run will send and which tools it can use to make
 *  changes, from the backend's own run manifest, before anything starts. Cancel runs nothing. */
export function RunReviewDialog({ actions }: { actions: RoutineActions }) {
  const copy = useRoutinesCopy()
  const words = copy.runReview
  const review = actions.review

  if (!review) {
    return null
  }

  const { job, preview } = review
  // Only worth offering when the run would send somewhere: otherwise the run already stays in Runs.
  const sends = Boolean(preview.manifest?.delivery.length)

  return (
    <ConfirmDialog
      confirmLabel={words.confirm}
      description={words.intro}
      dismissOnConfirm
      onClose={actions.cancelReview}
      onConfirm={actions.confirmReview}
      open
      secondaryAction={sends ? { label: words.testCopy, onClick: actions.runTestCopy } : undefined}
      title={words.title(routineTitle(job))}
    >
      {preview.manifest ? (
        <ManifestRows manifest={preview.manifest} preview={preview} />
      ) : (
        <p className="routines-field-note">
          {words.wouldFail} {preview.error}
        </p>
      )}
      {preview.paused && <p className="routines-field-note">{words.staysPaused}</p>}
      {sends && (
        <p className="routines-field-note" data-slot="run-review-test-copy-note">
          {words.testCopyNote}
        </p>
      )}
    </ConfirmDialog>
  )
}
