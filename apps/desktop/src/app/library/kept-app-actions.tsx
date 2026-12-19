import type { KeptAppAction, KeptAppSnapshotResult } from '@hermes/shared'
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { ConfirmDialog } from '@/components/ui/confirm-dialog'
import { Field } from '@/components/ui/field'
import { Input } from '@/components/ui/input'
import { useI18n } from '@/i18n'
import { downloadBlob } from '@/lib/download'
import { fmtDateTime } from '@/lib/time'
import {
  $focusedKeptAppsOwnerKey,
  approveKeptAppAction,
  exportKeptAppSnapshot,
  type KeptAppsOwner,
  newActionRequestId,
  runKeptAppAction
} from '@/store/kept-apps'
import { notify, notifyError } from '@/store/notifications'

import { KeptAppProposals } from './kept-app-proposals'

interface KeptAppActionsProps {
  actions: readonly KeptAppAction[]
  appId: string
  appTitle: string
  /** Resolves once the page's latest entries are on disk; rejects when they could not be saved. */
  beforeSnapshot: () => Promise<void>
  onApproved: (action: KeptAppAction) => void
  onRevoked: (actionId: string) => void
  owner: KeptAppsOwner
}

/** The file name a snapshot is offered under: the app's title, without path or shell characters. */
function snapshotFileName(appTitle: string): string {
  return `${appTitle.replace(/[^\w -]+/g, '').trim() || 'app'} snapshot.html`
}

/**
 * The kept app's approved buttons, drawn by the host beside the page, never inside it: the page
 * has no way to press them. Each press asks first, naming the agent and the one item it adds;
 * the request id is minted when the confirmation opens, so a double click proposes one item.
 */
export function KeptAppActions({
  actions,
  appId,
  appTitle,
  beforeSnapshot,
  onApproved,
  onRevoked,
  owner
}: KeptAppActionsProps) {
  const { t } = useI18n()
  const copy = t.artifactPreview.keepApp.actions
  const [running, setRunning] = useState<null | { action: KeptAppAction; requestId: string }>(null)
  const [value, setValue] = useState('')
  const [approving, setApproving] = useState(false)
  const [label, setLabel] = useState('')
  const [target, setTarget] = useState('')
  const [snapshot, setSnapshot] = useState<KeptAppSnapshotResult | null>(null)
  const [reviewing, setReviewing] = useState(false)
  const [taking, setTaking] = useState(false)

  // The snapshot reads the saved entries from disk, so the page's last change is saved first;
  // when that save fails the user is told and no file is offered. A result that lands after the
  // window moved to another agent is dropped: it is never offered under the agent now on screen.
  const takeSnapshot = async () => {
    setTaking(true)

    try {
      try {
        await beforeSnapshot()
      } catch (reason) {
        notifyError(reason, copy.snapshotUnsaved)

        return
      }

      const result = await exportKeptAppSnapshot(owner, appId)

      if ($focusedKeptAppsOwnerKey.get() === owner.key) {
        setSnapshot(result)
      }
    } catch (reason) {
      notifyError(reason, copy.snapshotFailed)
    } finally {
      setTaking(false)
    }
  }

  return (
    <>
      {actions.map(action => (
        <Button
          data-app-action={action.id}
          key={action.id}
          onClick={() => {
            setValue('')
            setRunning({ action, requestId: newActionRequestId() })
          }}
          size="sm"
        >
          {action.label}
        </Button>
      ))}
      <Button data-slot="kept-app-approve" onClick={() => setApproving(true)} size="sm" variant="secondary">
        {copy.approve}
      </Button>
      <Button data-slot="kept-app-proposals" onClick={() => setReviewing(true)} size="sm" variant="secondary">
        {copy.proposals}
      </Button>
      <Button
        aria-busy={taking || undefined}
        data-slot="kept-app-snapshot"
        disabled={taking}
        onClick={() => void takeSnapshot()}
        size="sm"
        variant="secondary"
      >
        {copy.snapshot}
      </Button>

      <ConfirmDialog
        confirmLabel={copy.runConfirm}
        description={running ? copy.runEffect(running.action.target, appTitle, owner.profile) : undefined}
        onClose={() => setRunning(null)}
        onConfirm={async () => {
          if (!running) {
            return
          }

          if (!value.trim()) {
            throw new Error(copy.valueRequired)
          }

          const receipt = await runKeptAppAction(owner, appId, running.action.id, value, running.requestId)
          notify({ kind: 'success', message: receipt.value, title: copy.proposed(receipt.target) })
        }}
        open={running !== null}
        title={running?.action.label ?? ''}
      >
        <Field label={copy.valueField}>
          <Input data-slot="kept-app-action-value" onChange={event => setValue(event.target.value)} value={value} />
        </Field>
      </ConfirmDialog>

      <ConfirmDialog
        confirmLabel={copy.approveConfirm}
        description={copy.approveDescription}
        onClose={() => setApproving(false)}
        onConfirm={async () => {
          onApproved(await approveKeptAppAction(owner, appId, label, target))
          setLabel('')
          setTarget('')
        }}
        open={approving}
        title={copy.approveTitle}
      >
        <Field label={copy.labelField}>
          <Input data-slot="kept-app-action-label" onChange={event => setLabel(event.target.value)} value={label} />
        </Field>
        <Field label={copy.targetField}>
          <Input data-slot="kept-app-action-target" onChange={event => setTarget(event.target.value)} value={target} />
        </Field>
      </ConfirmDialog>

      <KeptAppProposals
        actions={actions}
        appId={appId}
        onClose={() => setReviewing(false)}
        onRevoked={onRevoked}
        open={reviewing}
        owner={owner}
      />

      <ConfirmDialog
        confirmLabel={copy.snapshotSave}
        description={copy.snapshotDescription}
        onClose={() => setSnapshot(null)}
        onConfirm={() => {
          if (!snapshot) {
            return
          }

          downloadBlob(new Blob([snapshot.html], { type: 'text/html' }), snapshotFileName(appTitle))
        }}
        open={snapshot !== null}
        title={copy.snapshotTitle}
      >
        {snapshot?.panels.map(panel => (
          <p className="library-card-sub library-snapshot-line" data-slot="kept-app-snapshot-panel" key={panel.panel}>
            {copy.snapshotPanel(
              panel.source ?? appTitle,
              panel.identity,
              fmtDateTime.format(new Date(panel.taken_at)),
              panel.keys.length
            )}
          </p>
        ))}
      </ConfirmDialog>
    </>
  )
}
