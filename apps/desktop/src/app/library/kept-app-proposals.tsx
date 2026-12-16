import type { KeptAppAction, KeptAppReceipt } from '@hermes/shared'
import { useEffect, useState } from 'react'

import { Button } from '@/components/ui/button'
import { ConfirmDialog } from '@/components/ui/confirm-dialog'
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { useI18n } from '@/i18n'
import { fmtDateTime } from '@/lib/time'
import { type KeptAppsOwner, listKeptAppProposals, revokeKeptAppAction } from '@/store/kept-apps'
import { notifyError } from '@/store/notifications'

interface KeptAppProposalsProps {
  actions: readonly KeptAppAction[]
  appId: string
  onClose: () => void
  onRevoked: (actionId: string) => void
  open: boolean
  owner: KeptAppsOwner
}

/**
 * What the app's approved buttons did and which buttons it still has, read from the host's own
 * records (never the page). Revoking a button asks first; items it already proposed stay listed.
 */
export function KeptAppProposals({ actions, appId, onClose, onRevoked, open, owner }: KeptAppProposalsProps) {
  const { t } = useI18n()
  const copy = t.artifactPreview.keepApp.actions
  const [items, setItems] = useState<KeptAppReceipt[] | null>(null)
  const [revoking, setRevoking] = useState<KeptAppAction | null>(null)

  useEffect(() => {
    if (!open) {
      setItems(null)

      return
    }

    let live = true

    listKeptAppProposals(owner, appId)
      .then(next => live && setItems(next))
      .catch(error => {
        if (live) {
          setItems([])
          notifyError(error, copy.proposalsFailed)
        }
      })

    return () => {
      live = false
    }
  }, [appId, copy.proposalsFailed, open, owner])

  return (
    <>
      <Dialog onOpenChange={next => !next && onClose()} open={open && revoking === null}>
        <DialogContent className="max-w-lg" data-slot="kept-app-proposals-dialog">
          <DialogHeader>
            <DialogTitle>{copy.proposalsTitle}</DialogTitle>
            <DialogDescription>{copy.proposalsDescription}</DialogDescription>
          </DialogHeader>

          <section className="grid gap-2">
            <h3 className="library-proposals-heading">{copy.buttonsHeading}</h3>
            {actions.length === 0 ? (
              <p className="library-card-sub" data-slot="kept-app-no-actions">
                {copy.noButtons}
              </p>
            ) : (
              actions.map(action => (
                <div
                  className="flex items-center justify-between gap-3"
                  data-approved-action={action.id}
                  key={action.id}
                >
                  <span className="library-card-sub library-snapshot-line">
                    {copy.buttonLine(action.label, action.target, fmtDateTime.format(new Date(action.approved_at)))}
                  </span>
                  <Button
                    data-revoke-action={action.id}
                    onClick={() => setRevoking(action)}
                    size="sm"
                    variant="secondary"
                  >
                    {copy.revoke}
                  </Button>
                </div>
              ))
            )}
          </section>

          <section className="grid gap-2">
            <h3 className="library-proposals-heading">{copy.itemsHeading}</h3>
            {items === null ? null : items.length === 0 ? (
              <p className="library-card-sub" data-slot="kept-app-no-proposals">
                {copy.noProposals}
              </p>
            ) : (
              <ul className="grid gap-1">
                {items.map(item => (
                  <li className="library-card-sub library-snapshot-line" data-proposal={item.id} key={item.id}>
                    {copy.proposalLine(item.value, item.target, item.profile, fmtDateTime.format(new Date(item.at)))}
                  </li>
                ))}
              </ul>
            )}
          </section>
        </DialogContent>
      </Dialog>

      <ConfirmDialog
        confirmLabel={copy.revoke}
        description={revoking ? copy.revokeDescription(revoking.label, revoking.target) : undefined}
        destructive
        onClose={() => setRevoking(null)}
        onConfirm={async () => {
          if (!revoking) {
            return
          }

          await revokeKeptAppAction(owner, appId, revoking.id)
          onRevoked(revoking.id)
        }}
        open={revoking !== null}
        title={revoking ? copy.revokeTitle(revoking.label) : ''}
      />
    </>
  )
}
