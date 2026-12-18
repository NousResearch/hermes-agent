import { useStore } from '@nanostores/react'
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { ConfirmDialog } from '@/components/ui/confirm-dialog'
import { useContributions } from '@/contrib/react/use-contributions'

import {
  $temporaryChats,
  clearTemporaryChat,
  TEMPORARY_CHAT_PROVIDER_AREA,
  temporaryChatProviderFor,
  temporaryChatProviders
} from './modes'
import { useTemporaryChatCopy } from './temporary-chat-copy'

/** The strip above a temporary chat's composer: which provider vouches for it, what it keeps, and
 *  a confirmed Save into searchable history when the provider offers one. Renders nothing for a
 *  chat no installed provider reported. */
export function TemporaryChatLabel({ storedSessionId }: { storedSessionId: null | string }) {
  const copy = useTemporaryChatCopy()
  const marks = useStore($temporaryChats)
  const providers = temporaryChatProviders(useContributions(TEMPORARY_CHAT_PROVIDER_AREA))
  const provider = temporaryChatProviderFor(marks, providers, storedSessionId)
  const [confirming, setConfirming] = useState(false)

  if (!provider || !storedSessionId) {
    return null
  }

  const save = provider.save

  return (
    <div
      className="mx-auto mb-2 flex w-full max-w-(--composer-max-width,48rem) items-center gap-2 rounded-md border border-(--ui-border-subtle) px-3 py-2 text-xs"
      data-slot="temporary-chat-label"
      role="status"
    >
      <Codicon aria-hidden name="eye-closed" size="0.875rem" />
      <div className="min-w-0 flex-1">
        <strong className="font-medium">{copy.label(provider.label)}</strong>
        <span className="text-(--ui-text-tertiary)"> · {provider.retention}</span>
      </div>
      {save ? (
        <>
          <Button onClick={() => setConfirming(true)} size="xs" type="button" variant="outline">
            {copy.save}
          </Button>
          <ConfirmDialog
            busyLabel={copy.saving}
            confirmLabel={copy.saveConfirm}
            description={copy.saveBody}
            onClose={() => setConfirming(false)}
            onConfirm={async () => {
              await save(storedSessionId)
              clearTemporaryChat(storedSessionId)
            }}
            open={confirming}
            title={copy.saveTitle}
          />
        </>
      ) : null}
    </div>
  )
}
