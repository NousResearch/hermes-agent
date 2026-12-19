import type { KeptAppIssueBindingStatus, KeptAppIssueListResult } from '@hermes/shared'
import { useCallback, useEffect, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { ConfirmDialog } from '@/components/ui/confirm-dialog'
import { Field } from '@/components/ui/field'
import { Input } from '@/components/ui/input'
import { Textarea } from '@/components/ui/textarea'
import { useI18n } from '@/i18n'
import { fmtDateTime } from '@/lib/time'
import {
  bindKeptAppIssue,
  fileKeptAppIssue,
  type KeptAppsOwner,
  listKeptAppIssues,
  newActionRequestId,
  unbindKeptAppIssue
} from '@/store/kept-apps'
import { notify } from '@/store/notifications'

interface KeptAppIssuesProps {
  appId: string
  appTitle: string
  owner: KeptAppsOwner
}

/** The host a destination posts to, shown as text (never a link). */
function hostOf(api: string): string {
  return api.replace(/^https?:\/\//, '')
}

/**
 * Issue buttons for a kept app, drawn by the host beside the page. Served only to the owner on
 * this machine: when the gateway refuses the read (a shared viewer, a browser grant) nothing
 * renders, so there is nothing to press. Each press previews the agent, repo, host and the exact
 * title and body; the request id is minted when that preview opens and a synchronous guard drops
 * a second confirm while the first is in flight, so a double click files at most one issue.
 */
export function KeptAppIssues({ appId, appTitle, owner }: KeptAppIssuesProps) {
  const { t } = useI18n()
  const copy = t.artifactPreview.keepApp.issues
  const [state, setState] = useState<KeptAppIssueListResult | null>(null)
  const [binding, setBinding] = useState(false)
  const [label, setLabel] = useState('')
  const [repo, setRepo] = useState('')
  const [composing, setComposing] = useState<KeptAppIssueBindingStatus | null>(null)
  const [title, setTitle] = useState('')
  const [body, setBody] = useState('')
  const [preview, setPreview] = useState<null | { binding: KeptAppIssueBindingStatus; requestId: string }>(null)
  const [reviewing, setReviewing] = useState(false)
  const [revoking, setRevoking] = useState<KeptAppIssueBindingStatus | null>(null)
  const inFlight = useRef<null | string>(null)

  // Only the latest read for the current owner may set the controls: a slow answer for the
  // previous owner never draws its buttons under the agent now on screen.
  const readSeq = useRef(0)

  const refresh = useCallback(async () => {
    const seq = ++readSeq.current

    try {
      const next = await listKeptAppIssues(owner, appId)

      if (seq === readSeq.current) {
        setState(next)
      }
    } catch {
      if (seq === readSeq.current) {
        setState(null) // not the owner on this machine: no issue controls at all
      }
    }
  }, [owner, appId])

  useEffect(() => {
    setState(null)
    void refresh()
  }, [refresh])

  if (!state) {
    return null
  }

  const confirmFile = async () => {
    if (!preview || inFlight.current === preview.requestId) {
      return
    }

    inFlight.current = preview.requestId

    try {
      const receipt = await fileKeptAppIssue(owner, appId, preview.binding.id, title, body, preview.requestId)

      if (receipt.status === 'filed') {
        notify({ kind: 'success', message: receipt.title, title: copy.filed(receipt.repo, receipt.number ?? 0) })
      } else {
        notify({ kind: 'warning', message: receipt.title, title: copy.unknown(receipt.repo) })
      }

      setComposing(null)
      await refresh()
    } finally {
      inFlight.current = null
    }
  }

  return (
    <>
      {state.bindings.map(item => (
        <Button
          data-issue-button={item.id}
          disabled={item.status !== 'ready'}
          key={item.id}
          onClick={() => {
            setTitle('')
            setBody('')
            setComposing(item)
          }}
          size="sm"
        >
          {item.label}
        </Button>
      ))}
      <Button data-slot="kept-app-issue-bind" onClick={() => setBinding(true)} size="sm" variant="secondary">
        {copy.bind}
      </Button>
      <Button data-slot="kept-app-issue-receipts" onClick={() => setReviewing(true)} size="sm" variant="secondary">
        {copy.receipts}
      </Button>

      <ConfirmDialog
        confirmLabel={copy.bindConfirm}
        description={copy.bindDescription(hostOf(state.api), state.agent)}
        onClose={() => setBinding(false)}
        onConfirm={async () => {
          await bindKeptAppIssue(owner, appId, label, repo, state.app_revision)
          setLabel('')
          setRepo('')
          await refresh()
        }}
        open={binding}
        title={copy.bindTitle}
      >
        <Field label={copy.labelField}>
          <Input data-slot="kept-app-issue-label" onChange={event => setLabel(event.target.value)} value={label} />
        </Field>
        <Field label={copy.repoField}>
          <Input
            data-slot="kept-app-issue-repo"
            onChange={event => setRepo(event.target.value)}
            placeholder="owner/name"
            value={repo}
          />
        </Field>
      </ConfirmDialog>

      <ConfirmDialog
        confirmLabel={copy.review}
        description={composing ? copy.composeDescription(composing.repo, appTitle) : undefined}
        onClose={() => setComposing(null)}
        onConfirm={() => {
          if (!composing) {
            return
          }

          if (!title.trim()) {
            throw new Error(copy.titleRequired)
          }

          setPreview({ binding: composing, requestId: newActionRequestId() })
        }}
        open={composing !== null && preview === null}
        title={composing?.label ?? ''}
      >
        <Field label={copy.titleField}>
          <Input data-slot="kept-app-issue-title" onChange={event => setTitle(event.target.value)} value={title} />
        </Field>
        <Field label={copy.bodyField}>
          <Textarea data-slot="kept-app-issue-body" onChange={event => setBody(event.target.value)} value={body} />
        </Field>
      </ConfirmDialog>

      <ConfirmDialog
        confirmLabel={copy.fileConfirm}
        description={
          preview ? copy.previewEffect(preview.binding.repo, hostOf(preview.binding.api), owner.profile) : undefined
        }
        onClose={() => setPreview(null)}
        onConfirm={confirmFile}
        open={preview !== null}
        title={copy.previewTitle}
      >
        <dl className="library-card-sub" data-slot="kept-app-issue-preview">
          <dt>{copy.titleField}</dt>
          <dd data-slot="kept-app-issue-preview-title">{title.trim()}</dd>
          <dt>{copy.bodyField}</dt>
          <dd className="library-snapshot-line" data-slot="kept-app-issue-preview-body">
            {body || copy.emptyBody}
          </dd>
        </dl>
      </ConfirmDialog>

      <ConfirmDialog
        confirmLabel={copy.close}
        description={copy.receiptsDescription}
        onClose={() => setReviewing(false)}
        onConfirm={() => undefined}
        open={reviewing}
        title={copy.receiptsTitle}
      >
        <div data-slot="kept-app-issue-receipt-list">
          {state.bindings.length === 0 && <p className="library-card-sub">{copy.noButtons}</p>}
          {state.bindings.map(item => (
            <p className="library-card-sub" data-issue-binding={item.id} key={item.id}>
              {copy.buttonLine(item.label, item.repo, hostOf(item.api), item.status)}{' '}
              <Button onClick={() => setRevoking(item)} size="sm" variant="ghost">
                {copy.revoke}
              </Button>
            </p>
          ))}
          {state.filed.length === 0 && <p className="library-card-sub">{copy.noReceipts}</p>}
          {state.filed.map(receipt => (
            <p className="library-card-sub" data-issue-receipt={receipt.id} key={receipt.id}>
              {copy.receiptLine(
                receipt.title,
                receipt.repo,
                receipt.status === 'filed' ? `#${receipt.number}` : copy.statusUnknown,
                fmtDateTime.format(new Date(receipt.at))
              )}
            </p>
          ))}
        </div>
      </ConfirmDialog>

      <ConfirmDialog
        confirmLabel={copy.revoke}
        description={revoking ? copy.revokeDescription(revoking.label, revoking.repo) : undefined}
        destructive
        onClose={() => setRevoking(null)}
        onConfirm={async () => {
          if (revoking) {
            await unbindKeptAppIssue(owner, appId, revoking.id)
            await refresh()
          }
        }}
        open={revoking !== null}
        title={revoking ? copy.revokeTitle(revoking.label) : ''}
      />
    </>
  )
}
