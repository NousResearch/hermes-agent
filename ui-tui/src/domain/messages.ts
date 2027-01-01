import type { SessionInfo } from '@hermes/shared/gateway-types'

import { storedClarifyRows } from '../app/clarifyTranscript.js'
import { LONG_MSG } from '../config/limits.js'
import { t } from '../i18n/runtime.js'
import { labelMediaNotes } from '../lib/imageNotes.js'
import { buildVerboseToolTrailLine } from '../lib/text.js'
import type { Msg } from '../types.js'

export const introMsg = (info: SessionInfo): Msg => ({ info, kind: 'intro', role: 'system', text: '' })

export const userDisplay = (text: string) => {
  if (text.length <= LONG_MSG) {
    return text
  }

  const first = text.split('\n')[0]?.trim() ?? ''
  const words = first.split(/\s+/).filter(Boolean)
  const prefix = (words.length > 1 ? words.slice(0, 4).join(' ') : first).slice(0, 80)

  return t('libText.messages.longMessage', prefix || t('libText.messages.messageFallback'))
}

type TimelineEventText = (row: TranscriptRow, text: string) => string

const backgroundFinished: TimelineEventText = ({ display_kind, display_metadata: meta }) => {
  const count = meta && typeof meta.task_count === 'number' ? meta.task_count : undefined

  const label =
    display_kind === 'process_complete'
      ? t('libText.messages.backgroundProcessFinished')
      : count === undefined
        ? t('libText.messages.backgroundAgentWorkFinished')
        : t(
            count === 1
              ? 'libText.messages.backgroundAgentsFinishedOne'
              : 'libText.messages.backgroundAgentsFinishedOther',
            count
          )

  return typeof meta?.display_text === 'string' ? meta.display_text : label
}

/** The system line each display-only row kind renders as. */
const TIMELINE_EVENTS: Record<string, TimelineEventText> = {
  async_delegation_complete: backgroundFinished,
  auto_continue: () => t('libText.messages.resumedInterruptedTurn'),
  model_switch: () => t('libText.messages.modelChanged'),
  personality_switch: () => t('libText.messages.personalityChanged'),
  // A plugin's card (ctx.post_card): people read its own text, not the model's factual line.
  plugin_card: ({ display_metadata: meta }, text) =>
    typeof meta?.display_text === 'string' && meta.display_text.trim() ? meta.display_text : text,
  process_complete: backgroundFinished
}

/** The rows Hermes wrote rather than the user: a timeline event's dim ◈ marker, or a delivered background
 * result (a cron report, a hook or Kanban wake) as its title and text. Null for a message. */
const noticeRows = (row: TranscriptRow, text: string): Msg[] | null => {
  const { display_kind, display_metadata: meta } = row

  if (display_kind && Object.hasOwn(TIMELINE_EVENTS, display_kind)) {
    return [{ kind: 'event', role: 'system', text: TIMELINE_EVENTS[display_kind]!(row, text) }]
  }

  if (display_kind !== 'internal_notification' || meta?.presentation !== 'notice') {
    return null
  }

  const title = typeof meta.display_text === 'string' ? meta.display_text.trim() : ''

  return [...(title ? [{ kind: 'event', role: 'system', text: title } as Msg] : []), { role: 'system', text }]
}

/** A resumed user row's durable message row (backtrack browsing finds its prompt by it). */
const storedRowId = (role: string, rowId: unknown): Pick<Msg, 'rowId'> =>
  role === 'user' && Number.isSafeInteger(rowId) && (rowId as number) > 0 ? { rowId: rowId as number } : {}

/** A resumed tool row joins the next reply's trail; a clarify row shows what the live turn wrote after its trail
 * (the answers bubble, or the abandoned form's system line). Returns the trail lines still pending. */
const pushToolRow = (out: Msg[], pending: string[], row: TranscriptRow): string[] => {
  const { content, context, name } = row
  const clarify = name === 'clarify' && content ? storedClarifyRows(content) : null

  if (!clarify) {
    // The gateway ships the (redacted, capped) result text and args on the row, so a
    // resumed tool row carries the same expandable block a live row does
    // instead of collapsing to a 72-char note. See ToolTrail's per-row toggle.
    // Stored canonical rows carry raw `content` with a derived `text`; never
    // surface that raw content through the trail.
    const hasStoredContent = typeof content === 'string'
    const resultText = !hasStoredContent && typeof row.text === 'string' && row.text.trim() ? row.text : undefined
    const argsText = !hasStoredContent && row.args ? JSON.stringify(row.args, null, 2) : undefined

    return [...pending, buildVerboseToolTrailLine(name ?? 'tool', context ?? '', false, undefined, argsText, resultText)]
  }

  out.push({ kind: 'trail', role: 'system', text: '', tools: [...pending, clarify.trail] })
  out.push(
    clarify.abandoned
      ? { role: 'system', text: clarify.text }
      : { role: 'user', text: clarify.text, userSource: 'clarify' }
  )

  return []
}

// A stored user turn shows its audio/video hints as [audio: name] / [video: name] labels.
const storedRowText = (role: string, text: string) => (role === 'user' ? labelMediaNotes(text) : text)

// A resumed failed-turn boundary row is failure copy, not an answer: /copy skips it.
const noAnswerMark = (displayKind: unknown): Partial<Msg> => (displayKind === 'failed_turn' ? { noAnswer: true } : {})

export const toTranscriptMessages = (rows: unknown): Msg[] => {
  if (!Array.isArray(rows)) {
    return []
  }

  const out: Msg[] = []
  let pending: string[] = []

  for (const row of rows) {
    if (!row || typeof row !== 'object') {
      continue
    }

    const { args, content, context, display_kind, name, role, row_id, text, timestamp } = row as TranscriptRow

    const createdAt =
      typeof timestamp === 'number' && Number.isFinite(timestamp) && timestamp > 0 ? timestamp : undefined

    if (role === 'tool') {
      pending = pushToolRow(out, pending, { args, content, context, name, text })

      continue
    }

    if (typeof text !== 'string' || !text.trim()) {
      continue
    }

    // Hidden compaction handoffs are skipped entirely.
    if (display_kind === 'hidden') {
      continue
    }

    const notice = noticeRows(row as TranscriptRow, text)

    if (notice) {
      out.push(...notice)
      pending = []

      continue
    }

    if (role === 'assistant') {
      out.push({
        role,
        text,
        ...(createdAt !== undefined && { createdAt }),
        ...(pending.length && { tools: pending }),
        ...noAnswerMark(display_kind)
      })
      pending = []
    } else if (role === 'user' || role === 'system') {
      out.push({ role, text: storedRowText(role, text), ...(createdAt !== undefined && { createdAt }), ...storedRowId(role, row_id) })
      pending = []
    }
  }

  return out
}

export const fmtDuration = (ms: number) => {
  const t = Math.max(0, Math.floor(ms / 1000))
  const h = Math.floor(t / 3600)
  const m = Math.floor((t % 3600) / 60)
  const s = t % 60

  return h > 0 ? `${h}h ${m}m` : m > 0 ? `${m}m ${s}s` : `${s}s`
}

interface TranscriptRow {
  args?: Record<string, unknown>
  content?: string
  context?: string
  display_kind?: string
  display_metadata?: { task_count?: number; [key: string]: unknown }
  name?: string
  role?: string
  row_id?: number
  text?: string
  timestamp?: number
}
