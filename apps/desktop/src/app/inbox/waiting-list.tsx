import { useStore } from '@nanostores/react'
import { type FormEvent, useCallback, useState } from 'react'
import { useNavigate } from 'react-router'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { useI18n } from '@/i18n'
import { relativeTime } from '@/lib/time'
import { useAnswerActivity } from '@/lib/use-answer-activity'
import { cn } from '@/lib/utils'
import { $inboxWaiting, answerWaiting, reportAnswering, type WaitingReply, type WaitingRow } from '@/store/inbox'
import { notify, notifyError } from '@/store/notifications'
import { requestSessionResume } from '@/store/session'
import { canOpenSessionOwner } from '@/store/session-owner-open'
import { sessionOwnerRouteFromRow } from '@/store/session-request-router'

import { openSession } from '../open-session'

interface WaitingCardProps {
  agentLabel?: string
  now: number
  row: WaitingRow
}

/** What the row asks. What can be allowed from here is never cut. */
function WaitingText({ row }: { row: WaitingRow }) {
  const { t } = useI18n()
  const whole = row.kind === 'approval' && !row.see_chat

  return (
    <>
        <p
          className={cn(
            'text-[0.8125rem] font-medium wrap-anywhere whitespace-pre-wrap text-foreground',
            row.kind === 'approval' && 'font-mono text-xs',
            !whole && 'line-clamp-6'
          )}
        >
          {row.text}
        </p>
        {row.detail && (
          <p className={cn('text-xs wrap-anywhere whitespace-pre-wrap text-(--ui-text-secondary)', !whole && 'line-clamp-3')}>
            {row.detail}
          </p>
        )}
        {row.see_chat && <p className="text-xs text-(--ui-text-secondary)">{t.inbox.waiting.seeChat}</p>}
    </>
  )
}

function WaitingCard({ agentLabel, now, row }: WaitingCardProps) {
  const { locale, t } = useI18n()
  const copy = t.inbox.waiting
  const navigate = useNavigate()
  const [busy, setBusy] = useState(false)
  const [picked, setPicked] = useState<readonly number[]>([])
  const [text, setText] = useState('')
  const typed = row.kind === 'question' || row.kind === 'card'
  // Only a kept question can be dropped: its turn is over, or went on without it.
  const droppable = row.kind === 'question' && (row.blocks === 'chat' || row.blocks === 'nothing')

  const answering = useAnswerActivity(
    row.request_id,
    useCallback(() => reportAnswering(row), [row])
  )

  const send = (reply: WaitingReply) => {
    setBusy(true)

    return answerWaiting(row, reply)
      .then(
        ({ answer, status }) => {
          if (status === 'already_answered') {
            notify({ icon: 'inbox', kind: 'info', message: copy.alreadyAnswered(answer ?? '') })
          } else if (status === 'in_chat') {
            notify({ icon: 'inbox', kind: 'info', message: copy.inChat })
          } else if (status === 'see_chat') {
            notify({ icon: 'inbox', kind: 'info', message: copy.seeChat })
          } else if (status === 'gone') {
            notify({ icon: 'inbox', kind: 'info', message: copy.gone })
          }
        },
        error => notifyError(error, copy.answerFailed)
      )
      .finally(() => setBusy(false))
  }

  const toggle = (index: number) => {
    answering()
    setPicked(picked.includes(index) ? picked.filter(entry => entry !== index) : [...picked, index].sort((a, b) => a - b))
  }

  const choose = (choice: string, index: number) => (row.multi_select ? toggle(index) : void send({ picks: [choice] }))

  const words = text.trim()

  const submit = (event: FormEvent) => {
    event.preventDefault()

    if (picked.length > 0 || words) {
      void send({
        ...(picked.length > 0 && { picks: picked.map(index => row.choices[index]) }),
        ...(words && { text: words })
      })
    }
  }

  const openChat = () => {
    const ownerRoute = sessionOwnerRouteFromRow({
      connection_id: row.connectionId ?? undefined,
      profile: row.profile
    })

    if (canOpenSessionOwner(row.session_id, ownerRoute)) {
      requestSessionResume(row.session_id, ownerRoute)
      openSession(row.session_id, navigate, 'in-place', { ownerRoute, workspaceMode: 'sessions' })
    }
  }

  const openButton = row.session_id && (
    <Button onClick={openChat} size="sm" type="button" variant="text">
      {copy.openChat}
    </Button>
  )

  return (
    <li
      className="flex flex-col gap-2 rounded-(--portal-radius-settings-card,var(--radius-xl)) bg-(--ui-bg-card) px-4 py-3"
      data-slot="inbox-waiting-item"
    >
      <div className="flex min-w-0 items-center gap-2">
        <Badge size="xs" variant={row.blocks === 'nothing' ? 'muted' : 'warn'}>
          {copy.kinds[row.kind]}
        </Badge>
        <span className="min-w-0 truncate text-xs text-(--ui-text-secondary)">{row.asker || copy.untitled}</span>
        {agentLabel && <span className="max-w-1/3 truncate text-xs text-(--ui-text-tertiary)">{agentLabel}</span>}
        <span className="ml-auto shrink-0 text-[0.6875rem] text-(--ui-text-tertiary) tabular-nums">
          {row.since > 0 && relativeTime(Math.min(row.since * 1000, now), now, locale)}
        </span>
      </div>
      <WaitingText row={row} />
      <p className="text-xs text-(--ui-text-tertiary)">{copy.blocks[row.blocks](row.held)}</p>
      {row.choices.length > 0 && (
        <div className="flex flex-wrap gap-2">
          {row.choices.map((choice, index) => (
            <Button
              aria-pressed={row.multi_select ? picked.includes(index) : undefined}
              className="h-auto min-h-7 max-w-full text-left whitespace-normal"
              disabled={busy}
              key={choice}
              onClick={() => choose(choice, index)}
              size="sm"
              variant={picked.includes(index) ? 'default' : 'outline'}
            >
              {typed ? choice : (copy.choices[choice] ?? choice)}
            </Button>
          ))}
          {!typed && openButton}
        </div>
      )}
      {typed && (
        <form className="flex flex-wrap items-center gap-2" onSubmit={submit}>
          <Input
            aria-label={copy.answerLabel}
            className="min-w-40 flex-1"
            disabled={busy}
            onChange={event => {
              answering()
              setText(event.target.value)
            }}
            placeholder={copy.answerLabel}
            size="sm"
            value={text}
          />
          <Button disabled={busy || (picked.length === 0 && !words)} size="sm" type="submit">
            {t.common.send}
          </Button>
          {openButton}
          {droppable && (
            <Button disabled={busy} onClick={() => void send({ dismiss: true })} size="sm" type="button" variant="text">
              {copy.dismiss}
            </Button>
          )}
        </form>
      )}
    </li>
  )
}

interface WaitingListProps {
  agentLabel: (profile: string) => string | undefined
  now: number
}

/** What needs the user's answer, above the results. Nothing waiting draws nothing. */
export function WaitingList({ agentLabel, now }: WaitingListProps) {
  const { t } = useI18n()
  const rows = useStore($inboxWaiting)

  if (rows.length === 0) {
    return null
  }

  return (
    <section aria-label={t.inbox.waiting.title} className="inbox-waiting mx-auto max-w-3xl px-3 pt-1 pb-5">
      <h2 className="pb-2 text-xs font-semibold text-(--ui-text-secondary)">{t.inbox.waiting.title}</h2>
      <ul className="flex flex-col gap-2">
        {rows.map(row => (
          <WaitingCard agentLabel={agentLabel(row.profile)} key={row.key} now={now} row={row} />
        ))}
      </ul>
    </section>
  )
}
