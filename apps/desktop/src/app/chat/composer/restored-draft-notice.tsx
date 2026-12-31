import { useStore } from '@nanostores/react'
import { computed } from 'nanostores'

import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import { $goneDraftKeys, clearSessionDraft, takeSessionDraft } from '@/store/composer'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { recordFriction } from '@/store/desktop-metrics'
import { $fleetRoster } from '@/store/fleet-roster'
import { offeredGoneDraft } from '@/store/gone-drafts'
import { $activeGatewayProfile, $newChatConnectionId, $newChatProfile, $newChatRoute } from '@/store/profile'
import { $connection } from '@/store/session'

// Every store the answer is read from: the waiting texts, the new chat's agent, and who an alias stands for.
const $offeredGoneDraft = computed(
  [
    $goneDraftKeys,
    $newChatRoute,
    $newChatProfile,
    $newChatConnectionId,
    $activeGatewayProfile,
    $connection,
    $connectionsRegistry,
    $fleetRoster
  ],
  offeredGoneDraft
)

/**
 * Offers the unsent message of a chat that no longer exists (#111868) above a
 * new chat with the same agent. Never fills the box by itself: the text waits
 * until the user restores or discards it.
 */
export function RestoredDraftNotice({ onRestore }: { onRestore: (key: string) => void }) {
  const key = useStore($offeredGoneDraft)
  const { t } = useI18n()

  if (!key) {
    return null
  }

  const { attachments, text } = takeSessionDraft(key)

  return (
    <div
      className="flex items-center justify-between gap-2 rounded-lg border border-[color-mix(in_srgb,var(--dt-composer-ring)_32%,transparent)] bg-accent/18 px-2 py-1"
      data-slot="composer-restored-draft"
      role="status"
    >
      <div className="min-w-0 text-[0.7rem] text-muted-foreground/88">
        <div>{t.composer.unsentDraftNotice}</div>
        <div className="truncate text-foreground">
          {text.trim() || attachments.map(attachment => attachment.label).join(', ')}
        </div>
      </div>
      <div className="flex shrink-0 items-center gap-1">
        <Button
          className="h-6 rounded-md px-2 text-[0.68rem]"
          onClick={() => onRestore(key)}
          type="button"
          variant="ghost"
        >
          {t.zones.restore}
        </Button>
        <Button
          className="h-6 rounded-md px-2 text-[0.68rem]"
          onClick={() => {
            void recordFriction('notice_dismissed', 'restored_draft')
            clearSessionDraft(key)
          }}
          type="button"
          variant="ghost"
        >
          {t.composer.queueLostDiscard}
        </Button>
      </div>
    </div>
  )
}
