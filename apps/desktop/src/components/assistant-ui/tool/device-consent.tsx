'use client'

import { useStore } from '@nanostores/react'
import { type FC, useMemo, useState } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import { triggerHaptic } from '@/lib/haptics'
import { Loader2 } from '@/lib/icons'
import { notifyError } from '@/store/notifications'
import {
  $deviceConsents,
  answerDeviceConsent,
  type DeviceConsentChoice,
  type DeviceConsentRequest
} from '@/store/user-device'

/**
 * "Run on your computer?" — the consent card `device.authorize` parks in Ask every time mode,
 * one per pending tool call of the chat on screen. Allow asks Electron main to mint the grant.
 */
export const DeviceConsentStack: FC = () => {
  const sessionId = useStore(useSessionView().$runtimeId)
  const all = useStore($deviceConsents)
  const consents = useMemo(() => all.filter(request => request.sessionId === sessionId), [all, sessionId])

  if (!consents.length) {
    return null
  }

  return (
    <section className="grid w-full max-w-xl min-w-0 gap-2 py-2" data-slot="device-consent-stack">
      {consents.map(request => (
        <DeviceConsentCard key={request.requestId} request={request} />
      ))}
    </section>
  )
}

function DeviceConsentCard({ request }: { request: DeviceConsentRequest }) {
  const { t } = useI18n()
  const copy = t.assistant.approval.device
  const [submitting, setSubmitting] = useState<DeviceConsentChoice | null>(null)

  const respond = async (choice: DeviceConsentChoice) => {
    setSubmitting(choice)

    try {
      if (!(await answerDeviceConsent(request, choice))) {
        throw new Error(copy.sendFailed)
      }

      triggerHaptic(choice === 'deny' ? 'cancel' : 'submit')
    } catch (error) {
      notifyError(error, copy.sendFailed)
      setSubmitting(null)
    }
  }

  const busy = submitting !== null
  const detail = request.detail.trim()

  return (
    <article
      className="min-w-0 rounded-xl border border-(--ui-stroke-secondary) bg-(--ui-chat-surface-background)"
      data-request-id={request.requestId}
      data-slot="device-consent-card"
    >
      <div className="flex items-center gap-2 px-2.5 pt-2 text-xs text-(--ui-text-secondary)">
        <Codicon name="device-desktop" size="0.875rem" />
        <span>{copy.title}</span>
        <span className="ml-auto font-mono text-[0.6875rem] text-(--ui-text-tertiary)">{request.tool}</span>
      </div>
      <div className="grid gap-1.5 px-2.5 py-2 text-xs leading-relaxed">
        {request.summary.trim() && (
          <p className="m-0 min-w-0 break-words text-(--ui-text-primary)">{request.summary.trim()}</p>
        )}
        {/* The full command / path / patch: scrolls, never truncated. */}
        {detail && detail !== request.summary.trim() && (
          <pre
            className="m-0 max-h-48 min-w-0 overflow-auto rounded-md border border-(--ui-stroke-tertiary) px-2 py-1.5 font-mono text-[0.6875rem] whitespace-pre-wrap break-words text-(--ui-text-primary)"
            data-slot="device-consent-detail"
            tabIndex={0}
          >
            {detail}
          </pre>
        )}
      </div>
      <div className="flex items-center justify-end gap-1.5 px-2 pb-2 pt-1" data-slot="device-consent-actions">
        <Button disabled={busy} onClick={() => void respond('deny')} size="sm" variant="text">
          {submitting === 'deny' ? <Loader2 className="size-3 animate-spin" /> : copy.deny}
        </Button>
        <Button disabled={busy} onClick={() => void respond('session')} size="sm" variant="secondary">
          {submitting === 'session' ? <Loader2 className="size-3 animate-spin" /> : copy.allowSession}
        </Button>
        <Button disabled={busy} onClick={() => void respond('once')} size="sm">
          {submitting === 'once' ? <Loader2 className="size-3 animate-spin" /> : copy.allowOnce}
        </Button>
      </div>
    </article>
  )
}
