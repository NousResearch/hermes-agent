'use client'

import { savesUserDeviceAnswer } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { type FC, useMemo, useState } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import { triggerHaptic } from '@/lib/haptics'
import { Loader2 } from '@/lib/icons'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster } from '@/store/fleet-roster'
import { notifyError } from '@/store/notifications'
import { profileLabel } from '@/store/profile'
import { $deviceConsents, $userDevice, answerDeviceConsent, type DeviceConsentRequest } from '@/store/user-device'

/**
 * "Let <agent> use this computer?": the card a remote agent's first reach for this computer parks in its chat,
 * once per agent. Allow turns it On for that agent, Don't allow turns it Off (the agent's page switches it back);
 * where the answer is not kept, the card says so.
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

/** The agent's name as the sidebar shows it, and the saved connection it runs on. */
function useAgentNames({ agent }: DeviceConsentRequest): { machine: string; name: string } {
  const roster = useStore($fleetRoster)
  const registry = useStore($connectionsRegistry)
  const profile = agent.profile || 'default'

  const row = roster?.agents.find(
    entry => entry.connectionId === agent.connectionId && (entry.targetProfile || entry.profile) === profile
  )

  const machine =
    registry?.connections.find(entry => entry.id === agent.connectionId)?.label || row?.connectionLabel || ''

  return {
    machine,
    name:
      row?.profileMetadata?.title || profileLabel({ display_name: row?.profileMetadata?.display_name, name: profile })
  }
}

function DeviceConsentCard({ request }: { request: DeviceConsentRequest }) {
  const { t } = useI18n()
  const copy = t.assistant.approval.device
  const { machine, name } = useAgentNames(request)
  const [submitting, setSubmitting] = useState<'allow' | 'deny' | null>(null)
  const saved = savesUserDeviceAnswer(useStore($userDevice) ?? {}, request.agent)
  const summary = request.summary.trim()

  const respond = async (allowed: boolean) => {
    setSubmitting(allowed ? 'allow' : 'deny')

    try {
      await answerDeviceConsent(request, allowed)
      triggerHaptic(allowed ? 'submit' : 'cancel')
    } catch (error) {
      notifyError(error, copy.askFailed)
      setSubmitting(null)
    }
  }

  return (
    <article
      className="min-w-0 rounded-xl border border-(--ui-stroke-secondary) bg-(--ui-chat-surface-background)"
      data-request-id={request.requestId}
      data-slot="device-consent-card"
    >
      <div className="flex items-center gap-2 px-2.5 pt-2 text-xs font-medium text-(--ui-text-primary)">
        <Codicon name="device-desktop" size="0.875rem" />
        <span>{copy.askTitle(name, machine || copy.badge)}</span>
      </div>
      <div className="grid gap-1.5 px-2.5 py-2 text-xs leading-relaxed">
        {summary && (
          <p
            className="m-0 min-w-0 break-words font-mono text-[0.6875rem] text-(--ui-text-primary)"
            data-slot="device-consent-summary"
          >
            {summary}
          </p>
        )}
        <p className="m-0 min-w-0 text-(--ui-text-secondary)">{saved ? copy.askBody : copy.askBodyUnsaved}</p>
      </div>
      <div className="flex items-center justify-end gap-1.5 px-2 pb-2 pt-1" data-slot="device-consent-actions">
        <Button disabled={submitting !== null} onClick={() => void respond(false)} size="sm" variant="text">
          {submitting === 'deny' ? <Loader2 className="size-3 animate-spin" /> : copy.deny}
        </Button>
        <Button disabled={submitting !== null} onClick={() => void respond(true)} size="sm">
          {submitting === 'allow' ? <Loader2 className="size-3 animate-spin" /> : copy.allow}
        </Button>
      </div>
    </article>
  )
}
