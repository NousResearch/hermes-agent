import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'

export interface BrokenWatchNoticeProps {
  /** The backend's own words for the failure; shown only behind "Details". */
  detail: string
  name: string
  /** The app page's own Reconnect, when it has one. */
  onReconnect?: () => void
}

/** "Hermes couldn't check <app>": plain words first, the raw error behind a disclosure. */
export function BrokenWatchNotice({ detail, name, onReconnect }: BrokenWatchNoticeProps) {
  const { t } = useI18n()

  return (
    <div
      className="grid gap-1 text-[length:var(--portal-type-meta-size)] text-(--portal-badge-warn-ink)"
      data-slot="awareness-broken"
      role="alert"
    >
      <p>{t.awareness.watch.broken(name)}</p>
      <div className="flex flex-wrap items-center gap-3">
        {onReconnect ? (
          <Button className="h-auto px-0" onClick={onReconnect} size="inline" variant="textStrong">
            {t.connectorsPage.card.verb.reconnect}
          </Button>
        ) : null}
        <details className="min-w-0 text-(--portal-text-tertiary)" data-slot="awareness-broken-details">
          <summary className="cursor-pointer select-none">{t.awareness.watch.details}</summary>
          <p className="mt-1 break-words">{detail}</p>
        </details>
      </div>
    </div>
  )
}
