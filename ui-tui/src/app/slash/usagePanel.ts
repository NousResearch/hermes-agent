import { fmtDuration } from '../../domain/messages.js'
import { promptCacheLive } from '../../domain/usage.js'
import { t } from '../../i18n/runtime.js'
import type { TranslationKey } from '../../i18n/types.js'
import type { PanelSection } from '../../types.js'

/** Main's `/usage` session-totals panel (model, input / output / total tokens, API calls, the
 * context line, compressions), from main's `Usage` shape: the sidecar's `session.usage` RPC, or a
 * canonical owner's `session.stats` mapped through `usageFromTick`. */
export interface UsageTotals {
  cache_warm_until?: null | number
  calls?: null | number
  completion?: null | number
  compressions?: null | number
  context_estimated?: boolean | null
  context_max?: null | number
  context_percent?: null | number
  context_used?: null | number
  input?: null | number
  message_count?: null | number
  model?: null | string
  output?: null | number
  prompt?: null | number
  reasoning?: null | number
  session_started_at?: null | number
  total?: null | number
}

/** The classic CLI's `cli.py::format_duration_compact`, so a session's age reads the same on both
 * surfaces: `45s`, `12m`, `3h 5m`, `1.4d`. */
function fmtSpan(seconds: number): string {
  const s = Math.max(0, seconds)

  if (s < 60) {
    return `${Math.round(s)}s`
  }

  const minutes = s / 60

  if (minutes < 60) {
    return `${Math.round(minutes)}m`
  }

  const hours = minutes / 60

  if (hours < 24) {
    const remaining = Math.round(minutes % 60)

    return remaining ? `${Math.floor(hours)}h ${remaining}m` : `${Math.floor(hours)}h`
  }

  return `${(hours / 24).toFixed(1)}d`
}

export function usageTotalsSections(r: UsageTotals, nowMs: number = Date.now()): PanelSection[] {
  const f = (v: null | number | undefined) => (v ?? 0).toLocaleString()

  const row = (key: TranslationKey, value: string): [string, string][] => [[t(key), value]]
  const on = (v: null | number | undefined) => Boolean(v)

  const rows: [string, string][] = [
    [t('slashCmd.session.usage.rowModel'), r.model ?? ''],
    [t('slashCmd.session.usage.rowInputTokens'), f(r.input)],
    [t('slashCmd.session.usage.rowOutputTokens'), f(r.output)],
    ...(on(r.reasoning) ? row('slashCmd.session.usage.rowReasoningTokens', f(r.reasoning)) : []),
    ...(on(r.prompt) ? row('slashCmd.session.usage.rowPromptTokens', f(r.prompt)) : []),
    ...(on(r.completion) ? row('slashCmd.session.usage.rowCompletionTokens', f(r.completion)) : []),
    [t('slashCmd.session.usage.rowTotalTokens'), f(r.total)],
    [t('slashCmd.session.usage.rowApiCalls'), f(r.calls)],
    ...(r.session_started_at
      ? row('slashCmd.session.usage.rowSessionDuration', fmtSpan(nowMs / 1000 - r.session_started_at))
      : [])
  ]

  // The shared `Panel` renderer pads labels to 20 columns with no gap, and 'Prompt tokens (total)'
  // overruns that, so the value lands on the label. Pad to the classic CLI's own 26-column label
  // field (`_label_row` in cli_info_mixin) plus its space, so both surfaces read the same column and
  // no other panel's layout moves.
  const labelWidth = Math.max(27, ...rows.map(([k]) => k.length + 2))

  const sections: PanelSection[] = [{ rows: rows.map(([k, v]) => [k.padEnd(labelWidth), v] as [string, string]) }]

  if (r.context_max) {
    const mark = r.context_estimated ? '~' : ''
    sections.push({
      text: t(
        'slashCmd.session.usage.context',
        `${mark}${f(r.context_used)}`,
        f(r.context_max),
        `${mark}${r.context_percent}`
      )
    })
  }

  if (r.message_count) {
    sections.push({ text: t('slashCmd.session.usage.messages', f(r.message_count)) })
  }

  if (r.compressions) {
    sections.push({ text: t('slashCmd.session.usage.compressions', String(r.compressions)) })
  }

  const live = promptCacheLive(r.cache_warm_until, Date.now())

  if (live !== undefined) {
    sections.push({
      text: live
        ? t('slashCmd.session.usage.cacheLive', fmtDuration(r.cache_warm_until! * 1000 - Date.now()))
        : t('slashCmd.session.usage.cacheCold')
    })
  }

  return sections
}
