import { useStore } from '@nanostores/react'
import { useState } from 'react'
import { useNavigate } from 'react-router'

import { CAPABILITIES_ROUTE, navigateToWorkspacePage } from '@/app/routes'
import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle
} from '@/components/ui/dialog'
import { useContributions } from '@/contrib/react/use-contributions'
import { useI18n } from '@/i18n'

import {
  $temporaryChatRequest,
  closeTemporaryChatDialog,
  markTemporaryChat,
  TEMPORARY_CHAT_PROVIDER_AREA,
  type TemporaryChatProvider,
  temporaryChatProviders
} from './modes'
import { useTemporaryChatCopy } from './temporary-chat-copy'

function ProviderDetails({ provider }: { provider: TemporaryChatProvider }) {
  const copy = useTemporaryChatCopy()

  return (
    <div className="grid gap-3 text-sm" data-slot="temporary-chat-provider">
      <p className="text-(--ui-text-tertiary)">{copy.providedBy(provider.label)}</p>
      <section className="grid gap-1">
        <h3 className="font-medium">{copy.keptHeading}</h3>
        <p>{provider.retention}</p>
      </section>
      {provider.restrictions?.trim() ? (
        <section className="grid gap-1">
          <h3 className="font-medium">{copy.restrictionsHeading}</h3>
          <p>{provider.restrictions}</p>
        </section>
      ) : null}
      <p className="text-(--ui-text-tertiary)">{copy.modelNote}</p>
    </div>
  )
}

/** "New temporary chat" from an agent's menu. Names the installed provider and what it keeps
 *  before anything starts; with no provider it says the chat would be saved and offers plugins. */
export function TemporaryChatDialog() {
  const { t } = useI18n()
  const copy = useTemporaryChatCopy()
  const navigate = useNavigate()
  const request = useStore($temporaryChatRequest)
  const providers = temporaryChatProviders(useContributions(TEMPORARY_CHAT_PROVIDER_AREA))
  const provider = providers[0] ?? null
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<null | string>(null)

  const close = () => {
    setBusy(false)
    setError(null)
    closeTemporaryChatDialog()
  }

  const start = async () => {
    if (!request || !provider) {
      return
    }

    setBusy(true)
    setError(null)

    try {
      const sessionId = await provider.start({ connectionId: request.connectionId, profile: request.profile })

      if (!sessionId) {
        setError(copy.declined)
        setBusy(false)

        return
      }

      markTemporaryChat(sessionId, provider.key)
      close()
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
      setBusy(false)
    }
  }

  return (
    <Dialog onOpenChange={open => !open && close()} open={Boolean(request)}>
      <DialogContent data-slot="temporary-chat-dialog">
        {request ? (
          <>
            <DialogHeader>
              <DialogTitle>{provider ? copy.title(request.agentLabel) : copy.unavailableTitle}</DialogTitle>
              {provider ? null : <DialogDescription>{copy.unavailableBody}</DialogDescription>}
            </DialogHeader>
            {provider ? <ProviderDetails provider={provider} /> : null}
            {error ? (
              <p className="text-sm text-(--ui-text-danger)" role="alert">
                {error}
              </p>
            ) : null}
            <DialogFooter>
              <Button onClick={close} type="button" variant="outline">
                {provider ? t.common.cancel : copy.close}
              </Button>
              {provider ? (
                <Button disabled={busy} onClick={() => void start()} type="button">
                  {busy ? copy.starting : copy.start}
                </Button>
              ) : (
                <Button
                  onClick={() => {
                    close()
                    navigateToWorkspacePage(navigate, `${CAPABILITIES_ROUTE}?tab=plugins`)
                  }}
                  type="button"
                >
                  {copy.browsePlugins}
                </Button>
              )}
            </DialogFooter>
          </>
        ) : null}
      </DialogContent>
    </Dialog>
  )
}
