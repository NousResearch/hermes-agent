import { CopyButton } from '@/components/ui/copy-button'
import { useI18n } from '@/i18n'
import {
  type ClosedError,
  markClosedErrorSeen,
  removeClosedError
} from '@/store/closed-errors'

import { AskAboutErrorButton } from '../contrib/error-toasts'

import { closedErrorCopy } from './closed-error-copy'
import { TrayCard } from './tray-items'

/** An error or warning that closed by itself, in Notifications: its whole text, to read, copy or ask about. */
export function ClosedErrorCard({
  close,
  error,
  onDismiss
}: {
  /** Closes the tray for an action that goes elsewhere. */
  close: () => void
  error: ClosedError
  onDismiss: () => void
}) {
  const { locale, t } = useI18n()
  const { closedAt, count, notification, seen } = error
  const { detail, message, meta, origin, title } = notification
  const extra = detail && detail !== message ? detail : undefined

  return (
    <TrayCard
      data={{
        category: 'error',
        dismiss: {
          label: t.notifications.dismiss,
          run: () => {
            removeClosedError(error)
            onDismiss()
          }
        },
        headline: title ?? message,
        publishedAt: new Date(closedAt).toISOString(),
        sourceLabel: count > 1 ? closedErrorCopy(locale).happened(count) : undefined,
        summary: [title && message, meta].filter(Boolean).join('\n') || undefined
      }}
      unseen={!seen}
    >
      {extra && (
        <details className="discovery-tray-card-detail">
          <summary>{t.notifications.details}</summary>
          <pre data-selectable-text="true">{extra}</pre>
        </details>
      )}
      <div className="flex flex-wrap items-center gap-1.5 [&>div]:mt-0">
        <CopyButton
          appearance="inline"
          className="-ml-1.5"
          onCopied={() => markClosedErrorSeen(error)}
          text={[title, message, meta, extra].filter(Boolean).join('\n')}
        />
        {origin && (
          <AskAboutErrorButton
            disabled={false}
            notification={{ ...notification, origin }}
            onAsk={ask => {
              markClosedErrorSeen(error)
              close()
              ask()
            }}
          />
        )}
      </div>
    </TrayCard>
  )
}
