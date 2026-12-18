import { useStore } from '@nanostores/react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import { $freshDraftKey } from '@/store/composer'
import { $starterDraftNotices, dismissStarterDraftNotice } from '@/store/composer-seed'

/**
 * Above a draft a "Try asking" starter seeded while its app, skill or plugin was turned off for the
 * agent: says so before the user sends. It only informs. The draft text is left exactly as seeded and
 * nothing is turned on. Keyed by the composer's draft scope: once the chat has a session it reads
 * another key, so the notice goes away after the first send.
 */
export function StarterDraftNotice({ scopeKey }: { scopeKey: null | string }) {
  const freshKey = useStore($freshDraftKey)
  const key = scopeKey ?? freshKey
  const notice = useStore($starterDraftNotices)[key]
  const { t } = useI18n()

  if (!notice) {
    return null
  }

  return (
    <div
      className="flex items-center justify-between gap-2 rounded-lg border border-[color-mix(in_srgb,var(--dt-composer-ring)_32%,transparent)] bg-accent/18 px-2 py-1"
      data-slot="composer-starter-disabled"
      role="status"
    >
      <div className="flex min-w-0 items-center gap-1.5 text-[0.7rem] text-muted-foreground/88">
        <Codicon aria-hidden className="shrink-0" name="circle-slash" />
        <span>{t.composer.starterDisabledNotice(notice.name)}</span>
      </div>
      <Button
        aria-label={t.common.close}
        className="h-6 shrink-0 rounded-md px-2 text-[0.68rem]"
        onClick={() => dismissStarterDraftNotice(key)}
        type="button"
        variant="ghost"
      >
        ×
      </Button>
    </div>
  )
}
