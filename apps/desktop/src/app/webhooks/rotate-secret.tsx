import { useCallback, useEffect, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { ConfirmDialog } from '@/components/ui/confirm-dialog'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle
} from '@/components/ui/dialog'
import { rotateWebhookSecret } from '@/hermes'
import { useI18n } from '@/i18n'
import { notifyError } from '@/store/notifications'

import { ListRow } from '../settings/primitives'

import { CopyValueRow } from './copy-value-row'

interface RotatedSecret {
  name: string
  secret: string
}

interface WebhookRotateSecretProps {
  backendProfile: string
  onClose: () => void
  /** The route awaiting confirmation; null keeps the confirm dialog closed. */
  routeName: null | string
}

// Confirm → rotate → show the new secret once. The secret lives only in this
// component's state: closing the result dialog drops it, and the parent's
// profile-keyed owner unmounts it (and ignores a late completion) on a profile
// switch. Nothing re-reads it; the list never carries secrets.
export function WebhookRotateSecret({ backendProfile, onClose, routeName }: WebhookRotateSecretProps) {
  const { t } = useI18n()
  const w = t.webhooks
  const ownerActive = useRef(true)
  const [rotated, setRotated] = useState<null | RotatedSecret>(null)

  // Same StrictMode-safe ownership flag as the page owner.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- lifecycle ownership flag, not an atom mirror
  useEffect(() => {
    ownerActive.current = true

    return () => {
      ownerActive.current = false
    }
  }, [])

  // ConfirmDialog closes on resolve (dismissOnConfirm); throw keeps it open
  // with its inline error.
  const handleRotate = useCallback(async () => {
    if (!routeName) {
      return
    }

    try {
      const res = await rotateWebhookSecret(routeName, backendProfile)

      if (ownerActive.current) {
        setRotated({ name: routeName, secret: res.secret })
      }
    } catch (err) {
      if (!ownerActive.current) {
        return
      }

      notifyError(err, w.rotateFailed(routeName))
      throw err
    }
  }, [backendProfile, routeName, w])

  return (
    <>
      <ConfirmDialog
        busyLabel={w.rotating}
        cancelLabel={t.common.cancel}
        confirmLabel={w.rotateSecret}
        description={
          routeName ? (
            <>
              {w.rotateDescPrefix}
              <span className="font-medium text-foreground">{routeName}</span>
              {w.rotateDescSuffix}
            </>
          ) : null
        }
        destructive
        dismissOnConfirm
        onClose={onClose}
        onConfirm={handleRotate}
        open={routeName !== null}
        title={w.rotateTitle}
      />

      <Dialog onOpenChange={open => !open && setRotated(null)} open={rotated !== null}>
        <DialogContent className="max-w-lg">
          <DialogHeader>
            <DialogTitle>{w.rotatedTitle}</DialogTitle>
            {rotated && <DialogDescription>{w.rotatedSecretHint(rotated.name)}</DialogDescription>}
          </DialogHeader>
          {rotated && (
            <div className="grid gap-2">
              <ListRow action={<CopyValueRow copyLabel={w.copy} value={rotated.secret} />} title={w.secretOnce} wide />
              <DialogFooter>
                <Button onClick={() => setRotated(null)} size="sm">
                  {w.done}
                </Button>
              </DialogFooter>
            </div>
          )}
        </DialogContent>
      </Dialog>
    </>
  )
}
