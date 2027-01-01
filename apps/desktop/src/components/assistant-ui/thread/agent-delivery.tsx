import { type ToolCallMessagePartProps } from '@assistant-ui/react'
import { type FC, useEffect, useState } from 'react'

import { messageContentText } from '@/components/assistant-ui/thread/content'
import { AGENT_MESSAGE_RE, agentAvatarCache, resolveAgentAvatar } from '@/components/assistant-ui/thread/user-message'
import { useI18n } from '@/i18n'

// Sender-side inter-agent delivery: `hermes -p <agent> chat … -q "Message
// from 🤖 <sender>…"` run through the terminal tool IS the messaging
// pipeline (the Bot Mode / multi-profile convention shipped with #85855).
// Rendering it as a terminal transcript makes the sending bot's chat read
// like ops tooling; the user-facing truth is "Messaged X" and, when the
// quiet run returns the recipient's reply, "Message from X" — the same
// compact event notices the receiving chat shows.
const DELIVERY_COMMAND_RE =
  /(?:^|[;&|]\s*|\bhermes\s+)-p\s+("?)([a-z0-9][a-z0-9_-]{0,63})\1\s+chat\b[\s\S]*?-q\s+["']Message from/iu

export function deliveryTargetFromCommand(command: string): null | string {
  const match = DELIVERY_COMMAND_RE.exec(command)

  return match ? match[2].toLowerCase() : null
}

/** `@Dr. Foo`, `scribe@laptop`, `peer/scribe` → `dr. foo` / `scribe`: the
 *  routing alias a `message_agent` target and a "Message from" signature share. */
function agentKey(value: unknown): string {
  return typeof value === 'string'
    ? value
        .trim()
        .replace(/^@/, '')
        .replace(/@[^@]*$/, '')
        .split('/')
        .pop()!
        .toLowerCase()
    : ''
}

/** A `message_agent` target's routing keys: the whole target (a display name may hold a comma),
 *  and each comma-separated name of a fan-out. */
const targetKeys = (target: unknown): string[] =>
  typeof target === 'string' ? [target, ...target.split(',')].map(agentKey).filter(Boolean) : []

// A `message_agent` ack that queued nothing: the tool's refusal / failure statuses
// (`bots/dm_coordination.py`, `bots/delivery_status.py`). `ambiguous` is left out on
// purpose: the delivery may have landed, and a missed fold shows content.
const UNSENT_STATUSES = new Set(['cancelled', 'failed'])

type DeliveryAck = { error?: unknown; fan_out?: unknown; status?: unknown; to?: unknown }

/** A tool result as an object: rehydrated rows carry it parsed, a live one may still be JSON text. */
function ackOf(result: unknown): DeliveryAck | null {
  if (typeof result === 'string') {
    try {
      return ackOf(JSON.parse(result))
    } catch {
      return null
    }
  }

  return result && typeof result === 'object' && !Array.isArray(result) ? (result as DeliveryAck) : null
}

/** This ack definitely queued nothing: a failed status, or an error with no status (a refusal). */
function ackUnsent({ error, status }: DeliveryAck): boolean {
  return typeof status === 'string' ? UNSENT_STATUSES.has(status) : Boolean(error)
}

/**
 * Did this `message_agent` call reach `keys`? Only a result that says it queued nothing counts as
 * unsent (one fan-out entry per target; else the whole ack). A missing, still-running or unreadable
 * result counts as sent, which errs towards "expanded".
 */
function reachedTarget(result: unknown, keys: Set<string>): boolean {
  const ack = ackOf(result)
  const entries = Array.isArray(ack?.fan_out) ? (ack.fan_out as unknown[]).map(ackOf) : []
  const own = entries.filter((entry): entry is DeliveryAck => Boolean(entry && keys.has(agentKey(entry.to))))
  const verdicts = own.length ? own : ack ? [ack] : []

  return !verdicts.length || !verdicts.every(ackUnsent)
}

/**
 * Did THIS bot send a `message_agent` to `sender` in the CURRENT exchange of
 * `earlier` (the thread up to, not including, the inbound "Message from
 * <sender>" row)? True means that row is the teammate's answer to our dispatch
 * — the round trip is complete and the next assistant message addresses the
 * human, not the teammate. The scan stops at the nearest earlier human row or
 * previous inbound row from the same sender: one dispatch exempts only the
 * answer that follows it, never every later unsolicited delivery (#85884).
 * Matching the sender by handle OR display name (either may sign the inbound
 * row) errs towards "expanded": a missed fold shows content, a wrong fold hides it.
 * A call whose result says it was refused or failed queued nothing, so it is no
 * dispatch: the sender's next row is unsolicited and the reply to it folds.
 */
export function dispatchedTo(
  earlier: readonly { content?: unknown; role?: string }[],
  sender: (string | undefined)[]
): boolean {
  const keys = new Set(sender.map(agentKey).filter(Boolean))

  if (!keys.size) {
    return false
  }

  for (let i = earlier.length - 1; i >= 0; i--) {
    const row = earlier[i]

    if (row.role === 'user') {
      const inbound = AGENT_MESSAGE_RE.exec(messageContentText(row.content))

      if (!inbound || [inbound[1], inbound[2], inbound[3]].some(part => keys.has(agentKey(part)))) {
        return false
      }

      continue
    }

    if (row.role !== 'assistant' || !Array.isArray(row.content)) {
      continue
    }

    for (const part of row.content as {
      args?: { target?: unknown }
      result?: unknown
      toolName?: string
      type?: string
    }[]) {
      if (
        part?.type === 'tool-call' &&
        part.toolName === 'message_agent' &&
        targetKeys(part.args?.target).some(key => keys.has(key)) &&
        reachedTarget(part.result, keys)
      ) {
        return true
      }
    }
  }

  return false
}

/** Extract the recipient's reply text from the terminal result payload. */
export function replyTextFromResult(result: unknown): string {
  const container = (result ?? {}) as { content?: unknown; output?: unknown }
  let raw = ''

  if (typeof result === 'string') {
    raw = result
  } else if (typeof container.output === 'string') {
    raw = container.output
  } else if (Array.isArray(container.content)) {
    raw = container.content
      .map(entry => (typeof (entry as { text?: unknown })?.text === 'string' ? (entry as { text: string }).text : ''))
      .join('\n')
  }

  // Terminal results may be JSON-wrapped: {"output": "...", "exit_code": 0}
  if (raw.trimStart().startsWith('{')) {
    try {
      const parsed = JSON.parse(raw) as { output?: unknown }

      if (typeof parsed.output === 'string') {
        raw = parsed.output
      }
    } catch {
      /* not JSON — use as-is */
    }
  }

  // Drop session_id bookkeeping lines; what remains is the reply.
  return raw
    .split('\n')
    .filter(line => !/^session_id:\s/.test(line.trim()))
    .join('\n')
    .trim()
}

const NOTICE_CLASS =
  'flex max-w-[min(86%,44rem)] flex-col gap-0.5 self-center px-2 py-0.5 text-[0.6875rem] leading-5 text-muted-foreground/60'

const AgentGlyph: FC<{ handle: string }> = ({ handle }) => {
  const [avatar, setAvatar] = useState<null | string>(() => agentAvatarCache.get(handle.toLowerCase())?.url ?? null)

  useEffect(() => {
    let live = true

    void resolveAgentAvatar(handle).then(url => {
      if (live && url) {
        setAvatar(url)
      }
    })

    return () => {
      live = false
    }
  }, [handle])

  return avatar ? (
    <img alt="" aria-hidden className="size-4 shrink-0 rounded-full object-cover" src={avatar} />
  ) : (
    <span aria-hidden className="text-[0.8125rem] leading-none">
      🤖
    </span>
  )
}

/** "Messaged X" (+ "Message from X" once the reply lands) for a delivery
 *  command run via the terminal tool. Returns null when the command is not
 *  a delivery — caller falls through to the normal terminal row. */
export const AgentDeliveryNotice: FC<ToolCallMessagePartProps> = props => {
  const { t } = useI18n()
  const command = typeof props.args?.command === 'string' ? props.args.command : ''
  const target = deliveryTargetFromCommand(command)

  if (!target || props.isError) {
    return null
  }

  const pending = props.result === undefined
  const reply = pending ? '' : replyTextFromResult(props.result)
  // Strip a leading agent-message prefix if the recipient echoed one back.
  const replyBody = AGENT_MESSAGE_RE.exec(reply)?.[4] ?? reply

  return (
    <div className="flex w-full min-w-0 flex-col items-stretch gap-0.5">
      <div className={NOTICE_CLASS} data-slot="aui_agent-delivery-notice">
        <span className="flex items-center justify-center gap-1.5">
          <AgentGlyph handle={target} />
          <span className="wrap-anywhere">
            {pending ? 'Messaging' : 'Messaged'} {target}
            {pending ? '…' : ''}
          </span>
        </span>
      </div>
      {!pending && replyBody && (
        <div className={NOTICE_CLASS} data-slot="aui_agent-reply-notice">
          <span className="flex items-center justify-center gap-1.5">
            <AgentGlyph handle={target} />
            <span className="wrap-anywhere">{t.assistant.interAgent.messageFrom(target)}</span>
          </span>
          <details className="self-center">
            <summary className="cursor-pointer select-none text-center text-muted-foreground/45 hover:text-muted-foreground/70">
              {t.assistant.interAgent.showMessage}
            </summary>
            <div className="mt-1 max-w-[36rem] whitespace-pre-wrap rounded-lg border border-(--ui-stroke-tertiary) px-3 py-2 text-left text-[0.75rem] leading-5 text-foreground/85">
              {replyBody}
            </div>
          </details>
        </div>
      )}
    </div>
  )
}
