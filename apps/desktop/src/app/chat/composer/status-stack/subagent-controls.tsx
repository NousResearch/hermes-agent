import { gatewayFailureKind } from '@hermes/shared'
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { useI18n } from '@/i18n'
import { isMissingRpcMethod } from '@/lib/gateway-rpc'
import { requestForOwnedSession } from '@/store/session-states'

interface SubagentControlsProps {
  sessionId: string
  subagentId: string
  text: string
  setText: (text: string) => void
}

type SubagentAction = 'interrupt' | 'steer'

export function SubagentControls({ sessionId, subagentId, text, setText }: SubagentControlsProps) {
  const { t } = useI18n()
  const [pending, setPending] = useState(false)
  const [feedback, setFeedback] = useState('')
  const [failed, setFailed] = useState(false)
  // A missing method (-32601) makes that action unavailable. A refusal,
  // timeout or unresolved owner is per-request: the control stays usable so the user can retry.
  const [unsupported, setUnsupported] = useState<Partial<Record<SubagentAction, true>>>({})

  const send = async (action: SubagentAction) => {
    setPending(true)
    setFeedback('')
    setFailed(false)

    try {
      // Unlike global chrome, a child control must NEVER fall back to whichever
      // gateway happens to be active, even on a legacy unbound session.
      const result = await requestForOwnedSession<{ found?: boolean; status?: string }>(
        sessionId,
        async () => {
          throw new Error(t.agents.requestRejected)
        },
        `subagent.${action}`,
        { session_id: sessionId, subagent_id: subagentId, ...(action === 'steer' ? { text: text.trim() } : {}) }
      )

      if (action === 'steer' ? result.status !== 'queued' : !result.found) {
        throw new Error(t.agents.requestRejected)
      }

      setFeedback(action === 'steer' ? t.agents.steerQueued : t.agents.stopRequested)

      if (action === 'steer') {
        setText('')
      }
    } catch (error) {
      setFailed(true)

      if (isMissingRpcMethod(error)) {
        setUnsupported(previous => ({ ...previous, [action]: true }))
        setFeedback(action === 'steer' ? t.agents.steerUnavailable : t.agents.stopUnavailable)
      } else {
        setFeedback(gatewayFailureKind(error) === 'no_reply' ? t.agents.requestUnconfirmed : t.agents.requestRejected)
      }
    } finally {
      setPending(false)
    }
  }

  return (
    <form
      className="grid gap-1 pb-3"
      onKeyDown={event => event.stopPropagation()}
      onSubmit={event => {
        event.preventDefault()
        event.stopPropagation()

        if (text.trim() && !pending && !unsupported.steer) {
          void send('steer')
        }
      }}
    >
      <div className="flex min-w-0 items-center gap-1">
        <Input
          aria-label={t.agents.steerPlaceholder}
          disabled={pending}
          onChange={event => setText(event.target.value)}
          placeholder={t.agents.steerPlaceholder}
          value={text}
        />
        <Button disabled={pending || !text.trim() || unsupported.steer} size="xs" type="submit" variant="secondary">
          {t.agents.steer}
        </Button>
        <Button
          disabled={pending || unsupported.interrupt}
          onClick={() => void send('interrupt')}
          size="xs"
          type="button"
          variant="text"
        >
          {t.statusStack.stop}
        </Button>
      </div>
      {feedback && (
        <p className="text-xs text-(--ui-text-secondary)" role={failed ? 'alert' : 'status'}>
          {feedback}
        </p>
      )}
    </form>
  )
}
