import { useStore } from '@nanostores/react'
import { Dialog as DialogPrimitive } from 'radix-ui'
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { DialogCloseButton } from '@/components/ui/dialog'
import { ErrorIcon } from '@/components/ui/error-state'
import { useI18n } from '@/i18n'
import { Loader2, LogIn, SlidersHorizontal } from '@/lib/icons'
import { notify, notifyError } from '@/store/notifications'
import { $proxyReauthPrompt, dismissProxyReauthPrompt } from '@/store/proxy-reauth-prompt'
import { requestRoute } from '@/store/recovery-requests'

import { BootFailureModal } from './boot-failure-modal'
import { runProxySignIn } from './boot-failure-proxy-signin'

const GATEWAY_SETTINGS_ROUTE = '/settings?tab=gateway'

/** Modal prompt when a secondary/kept Auth proxy connection needs a fresh sign-in. */
export function ProxyReauthOverlay() {
  const prompt = useStore($proxyReauthPrompt)
  const { t } = useI18n()
  const [busy, setBusy] = useState(false)

  if (!prompt) {
    return null
  }

  const copy = t.boot.failure
  const dismiss = () => dismissProxyReauthPrompt()

  const signIn = async () => {
    setBusy(true)

    try {
      const outcome = await runProxySignIn(prompt.config)

      if (outcome.kind === 'cancelled') {
        return
      }

      if (outcome.kind === 'connected') {
        notify({
          kind: 'success',
          title: copy.signedInTitle,
          message: copy.signedInMessage
        })
        dismiss()
        window.location.reload()

        return
      }

      notify({
        kind: 'warning',
        title: copy.signInIncompleteTitle,
        message: outcome.error ? `${copy.signInIncompleteMessage}: ${outcome.error}` : copy.signInIncompleteMessage
      })
    } catch (error) {
      notifyError(error, copy.signInFailed)
    } finally {
      setBusy(false)
    }
  }

  const openGatewaySettings = () => {
    dismiss()
    requestRoute(GATEWAY_SETTINGS_ROUTE)
  }

  return (
    <BootFailureModal onDismiss={dismiss}>
      <div className="relative w-full max-w-[40rem] overflow-hidden rounded-xl border border-(--stroke-nous) bg-(--ui-chat-bubble-background) shadow-nous">
        <DialogCloseButton />
        <div className="flex items-start gap-3 px-5 py-4 pr-12">
          <ErrorIcon className="mt-0.5" size="1.25rem" />
          <div>
            <DialogPrimitive.Title asChild>
              <h2 className="text-[0.9375rem] font-semibold tracking-tight">{copy.remoteTitle}</h2>
            </DialogPrimitive.Title>
            <p className="mt-1 text-[0.8125rem] leading-5 text-(--ui-text-tertiary)">{copy.remoteDescription}</p>
          </div>
        </div>

        <div className="grid gap-4 p-5 pt-0">
          <div className="rounded-2xl border border-destructive/30 bg-destructive/10 px-4 py-3 text-xs text-destructive">
            {prompt.error}
          </div>

          <div className="flex flex-wrap gap-2">
            <Button disabled={busy} onClick={() => void signIn()}>
              {busy ? <Loader2 className="animate-spin" /> : <LogIn />}
              {copy.signOutAndSignIn}
            </Button>
            <Button onClick={openGatewaySettings} variant="secondary">
              <SlidersHorizontal />
              {copy.gatewaySettings}
            </Button>
          </div>
        </div>
      </div>
    </BootFailureModal>
  )
}
