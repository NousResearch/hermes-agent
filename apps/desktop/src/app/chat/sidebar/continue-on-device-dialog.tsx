import { type ReactNode, useEffect, useState } from 'react'

import { requestSessionHandoff, type SessionHandoff } from '@/api/webapp-access'
import { SETTINGS_ROUTE } from '@/app/routes'
import type { ActionItemSpec } from '@/components/ui/actions-menu'
import { Button } from '@/components/ui/button'
import { CopyButton } from '@/components/ui/copy-button'
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { ErrorBanner } from '@/components/ui/error-state'
import { useI18n } from '@/i18n'
import { triggerHaptic } from '@/lib/haptics'
import { notifyError } from '@/store/notifications'

import { useWebAccessAvailable } from '../../settings/web-access-settings'

type HandoffState =
  | { error: unknown; phase: 'error' }
  | { link: Extract<SessionHandoff, { available: true }>; phase: 'ready'; qr: string; until: number }
  | { phase: 'loading' }
  | { phase: 'unavailable'; reason: Extract<SessionHandoff, { available: false }>['reason'] }

async function renderQr(payload: string): Promise<string> {
  // Lazy: the QR encoder is only needed while a link is on screen.
  const QRCode = await import('qrcode')

  return QRCode.toDataURL(payload, { errorCorrectionLevel: 'M', margin: 1, width: 224 })
}

export function formatRemaining(ms: number): string {
  const seconds = Math.max(0, Math.ceil(ms / 1000))

  return `${Math.floor(seconds / 60)}:${(seconds % 60).toString().padStart(2, '0')}`
}

function useNow(active: boolean): number {
  const [now, setNow] = useState(() => Date.now())

  useEffect(() => {
    if (!active) {
      return
    }

    setNow(Date.now())
    const timer = window.setInterval(() => setNow(Date.now()), 1000)

    return () => window.clearInterval(timer)
  }, [active])

  return now
}

interface ContinueOnDeviceActionOptions {
  /** The chat belongs to this window's own (ambient) agent and connection. */
  ambient: boolean
  /** The chat's owner route, when the row has one; its profile wins over *profile*. */
  ownerRoute?: { profile?: string }
  profile?: null | string
  remote: boolean
  sessionId: string
}

/** A chat menu's "Continue on another device" item and the dialog it opens. Offered only by the
 *  native app on this computer's own connection (as Settings → Web access is), for its own chats. */
export function useContinueOnDeviceAction({
  ambient,
  ownerRoute,
  profile,
  remote,
  sessionId
}: ContinueOnDeviceActionOptions): {
  dialog: ReactNode
  items: ActionItemSpec[]
} {
  const { t } = useI18n()
  const [open, setOpen] = useState(false)
  const offered = useWebAccessAvailable() && ambient && !remote

  const items: ActionItemSpec[] = offered
    ? [
        {
          disabled: !sessionId,
          icon: 'device-mobile',
          label: t.settings.gateway.webAccess.handoff.menuItem,
          onSelect: () => {
            triggerHaptic('selection')
            setOpen(true)
          }
        }
      ]
    : []

  const dialog = open ? (
    <ContinueOnDeviceDialog
      onOpenChange={setOpen}
      open
      profile={ownerRoute?.profile ?? profile}
      sessionId={sessionId}
    />
  ) : null

  return { dialog, items }
}

interface ContinueOnDeviceDialogProps {
  onOpenChange: (open: boolean) => void
  open: boolean
  profile?: null | string
  sessionId: string
}

/** "Continue on another device": a QR code and link that open this chat in the Webapp on a phone or
 *  another computer. The link only names the chat; the device still signs in to the Webapp as usual,
 *  and the link stops working after a few minutes. Without a Webapp other devices can reach, the
 *  dialog says why and opens Settings → Web access instead. */
export function ContinueOnDeviceDialog({ onOpenChange, open, profile, sessionId }: ContinueOnDeviceDialogProps) {
  const { t } = useI18n()
  const h = t.settings.gateway.webAccess.handoff
  const [state, setState] = useState<HandoffState>({ phase: 'loading' })
  const [attempt, setAttempt] = useState(0)
  const now = useNow(open && state.phase === 'ready')

  useEffect(() => {
    if (!open) {
      return
    }

    let current = true
    setState({ phase: 'loading' })

    requestSessionHandoff(sessionId, profile)
      .then(async link => {
        if (!link.available) {
          current && setState({ phase: 'unavailable', reason: link.reason })

          return
        }

        const qr = await renderQr(link.url)

        current && setState({ link, phase: 'ready', qr, until: Date.now() + link.expires_in_seconds * 1000 })
      })
      .catch(error => current && setState({ error, phase: 'error' }))

    return () => {
      current = false
    }
  }, [attempt, open, profile, sessionId])

  const expired = state.phase === 'ready' && now >= state.until

  const openWebAccess = () => {
    onOpenChange(false)
    window.location.hash = `#${SETTINGS_ROUTE}?tab=web-access`
  }

  return (
    <Dialog onOpenChange={onOpenChange} open={open}>
      <DialogContent className="max-w-md" data-testid="continue-on-device-dialog">
        <DialogHeader>
          <DialogTitle>{h.title}</DialogTitle>
          <DialogDescription>
            {state.phase === 'unavailable' ? h.reasons[state.reason] : h.description}
          </DialogDescription>
        </DialogHeader>
        {state.phase === 'loading' && <p className="text-sm text-muted-foreground">{h.loading}</p>}
        {state.phase === 'error' && <ErrorBanner>{h.failed}</ErrorBanner>}
        {state.phase === 'unavailable' && (
          <div>
            <Button onClick={openWebAccess} type="button" variant="outline">
              {h.openSettings}
            </Button>
          </div>
        )}
        {state.phase === 'ready' && (
          <div className="grid justify-items-center gap-3">
            {expired ? (
              <p className="text-sm text-muted-foreground">{h.expired}</p>
            ) : (
              <img alt={h.qrAlt} className="size-56 rounded-md bg-white p-1" src={state.qr} />
            )}
            <code className="max-w-full break-all rounded bg-muted px-2 py-1 text-xs">{state.link.url}</code>
            <div className="flex items-center gap-2">
              {expired ? (
                <Button onClick={() => setAttempt(value => value + 1)} type="button">
                  {h.newLink}
                </Button>
              ) : (
                <>
                  <span className="text-xs text-muted-foreground">
                    {h.expiresIn(formatRemaining(state.until - now))}
                  </span>
                  <CopyButton
                    errorMessage={h.copyFailed}
                    label={h.copyLink}
                    onCopyError={error => notifyError(error, h.copyFailed)}
                    showLabel
                    text={state.link.url}
                  />
                </>
              )}
            </div>
          </div>
        )}
      </DialogContent>
    </Dialog>
  )
}
