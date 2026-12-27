import type { PromptRecheckDetachedHoldResult } from '@hermes/shared'
import { useEffect, useRef, useState } from 'react'

import { getOlderSessionMessages } from '@/api/sessions'
import { parseMaybeObject, toolCallFailed } from '@/components/assistant-ui/tool/fallback-model/format'
import { StatusRow } from '@/components/chat/status-row'
import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import type { HermesGateway } from '@/hermes'
import { useI18n } from '@/i18n'
import { type ChatMessage, chatMessageText, toChatMessages } from '@/lib/chat-messages'
import { Clock, Pause } from '@/lib/icons'
import type { QueuedPromptEntry } from '@/store/composer-queue'
import { assertSessionOwnerResolved } from '@/store/session-owner-resolution'
import { profileScopeForSessionOwner } from '@/store/session-request-router'
import { knownOwnerForSession, requestForOwnedSession } from '@/store/session-states'

interface WorkerPauseProps {
  admissionId: string
  gateway?: HermesGateway | null
  hold: NonNullable<QueuedPromptEntry['detachedHold']>
  queueKey: string
  sessionId: string
}

/** Read the owner's latest stored page, not the in-flight draft. Use the chat's display
 * projection, but no editable bubbles, replay controls or model-only reasoning. */
async function readProgress(queueKey: string, sessionId: string) {
  const owner = knownOwnerForSession(queueKey)
  assertSessionOwnerResolved(owner, { method: 'session.messages', sessionId })
  const page = await getOlderSessionMessages(sessionId, profileScopeForSessionOwner(owner), 0)

  return toChatMessages(page.messages)
}

function progressFailed(part: Extract<ChatMessage['parts'][number], { type: 'tool-call' }>) {
  const exit = parseMaybeObject(part.result).exit_code

  return toolCallFailed(part) || (typeof exit === 'number' && exit !== 0)
}

function ProgressDialog({
  queueKey,
  sessionId,
  close
}: Pick<WorkerPauseProps, 'queueKey' | 'sessionId'> & { close: () => void }) {
  const { t } = useI18n()
  const [messages, setMessages] = useState<ChatMessage[] | null>()
  const transcript = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const view = transcript.current

    if (messages && view) {
      view.scrollTop = view.scrollHeight
    }
  }, [messages])

  useEffect(() => {
    let current = true

    void readProgress(queueKey, sessionId).then(
      rows => {
        if (current) {
          setMessages(rows)
        }
      },
      () => {
        if (current) {
          setMessages(null)
        }
      }
    )

    return () => {
      current = false
    }
  }, [queueKey, sessionId])

  return (
    <Dialog onOpenChange={open => !open && close()} open>
      <DialogContent className="max-w-lg">
        <DialogHeader>
          <DialogTitle>{t.composer.workerInspect}</DialogTitle>
        </DialogHeader>
        <div className="max-h-[55dvh] space-y-3 overflow-y-auto text-sm break-words" ref={transcript}>
          {messages === undefined && t.common.loading}
          {messages === null && t.composer.workerReadFailed}
          {messages?.length === 0 && t.composer.workerNoProgress}
          {messages?.map(message => (
            <div className={message.role === 'user' ? 'rounded-md bg-muted p-2' : undefined} key={message.id}>
              <p className="whitespace-pre-wrap">{chatMessageText(message)}</p>
              {message.parts.map(
                part =>
                  part.type === 'tool-call' && (
                    <div className="font-mono text-xs text-muted-foreground" key={part.toolCallId}>
                      {part.toolName} ·{' '}
                      {part.result === undefined ? '…' : progressFailed(part) ? t.common.failed : t.common.done}
                    </div>
                  )
              )}
            </div>
          ))}
        </div>
      </DialogContent>
    </Dialog>
  )
}

export function DetachedWorkerPause({ admissionId, gateway, hold, queueKey, sessionId }: WorkerPauseProps) {
  const { locale, t } = useI18n()
  const c = t.composer
  const [now, setNow] = useState(Date.now)
  const [state, setState] = useState<'idle' | 'checking' | 'unverified' | 'failed'>('idle')
  const [inspect, setInspect] = useState(false)
  const [compact, setCompact] = useState(false)
  const remaining = Math.max(0, hold.deadline - now)

  useEffect(() => {
    if (!remaining) {
      return
    }
    const timer = window.setTimeout(() => setNow(Date.now()), Math.min(remaining, 1000))

    return () => window.clearTimeout(timer)
  }, [remaining])

  async function check() {
    if (!gateway || state === 'checking') {
      return
    }
    setState('checking')
    try {
      const result = await requestForOwnedSession<PromptRecheckDetachedHoldResult>(
        queueKey,
        gateway.request.bind(gateway),
        'prompt.recheck_detached_hold',
        { session_id: sessionId, admission_id: admissionId }
      )
      // Only the owner's pending fanout can lift the hold in this or another window.
      setState(result.status === 'unverified' ? 'unverified' : 'idle')
    } catch {
      setState('failed')
    }
  }

  if (remaining > 0) {
    const seconds = new Intl.NumberFormat(locale, { style: 'unit', unit: 'second', unitDisplay: 'narrow' })

    return (
      <StatusRow leading={<Clock className="size-3.5" />}>
        <div className="w-full text-xs">
          <div className="flex justify-between gap-2">
            {c.workerChecking}
            <span className="tabular-nums">{seconds.format(Math.ceil(remaining / 1000))}</span>
          </div>
          <progress
            aria-label={c.workerChecking}
            className="h-1 w-full"
            max={hold.duration}
            value={hold.duration - remaining}
          />
        </div>
      </StatusRow>
    )
  }

  const message = {
    idle: c.workerPaused,
    checking: c.workerChecking,
    unverified: c.workerStillPaused,
    failed: c.workerCheckFailed
  }

  if (compact) {
    return (
      <StatusRow expanded={false} leading={<Pause className="size-3.5" />} onActivate={() => setCompact(false)}>
        <span className="text-xs">{c.workerPaused}</span>
        <span className="text-xs text-muted-foreground">{c.queueExpand}</span>
      </StatusRow>
    )
  }

  return (
    <StatusRow leading={<Pause className="size-3.5" />}>
      <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1 text-xs">
        <span role="status">{message[state]}</span>
        <div className="flex flex-wrap items-center gap-1">
          <Button disabled={!gateway || state === 'checking'} onClick={check} size="sm" type="button">
            {c.workerCheckAgain}
          </Button>
          <Button disabled={!gateway} onClick={() => setInspect(true)} size="sm" type="button" variant="text">
            {c.workerInspect}
          </Button>
          <Button onClick={() => setCompact(true)} size="sm" type="button" variant="text">
            {c.workerLeavePaused}
          </Button>
        </div>
      </div>
      {inspect && <ProgressDialog close={() => setInspect(false)} queueKey={queueKey} sessionId={sessionId} />}
    </StatusRow>
  )
}
