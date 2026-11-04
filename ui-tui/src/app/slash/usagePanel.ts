import { fmtDuration } from '../../domain/messages.js'
import { promptCacheLive } from '../../domain/usage.js'
import { t } from '../../i18n/runtime.js'
import type { PanelSection } from '../../types.js'

/** Main's `/usage` session-totals panel (model, input / output / total tokens, API calls, the
 * context line, compressions), from main's `Usage` shape: the sidecar's `session.usage` RPC, or a
 * canonical owner's `session.stats` mapped through `usageFromTick`. */
export interface UsageTotals {
  cache_warm_until?: null | number
  calls?: null | number
  compressions?: null | number
  context_estimated?: boolean | null
  context_max?: null | number
  context_percent?: null | number
  context_used?: null | number
  input?: null | number
  model?: null | string
  output?: null | number
  total?: null | number
}

export function usageTotalsSections(r: UsageTotals): PanelSection[] {
  const f = (v: null | number | undefined) => (v ?? 0).toLocaleString()

  const rows: [string, string][] = [
    [t('slashCmd.session.usage.rowModel'), r.model ?? ''],
    [t('slashCmd.session.usage.rowInputTokens'), f(r.input)],
    [t('slashCmd.session.usage.rowOutputTokens'), f(r.output)],
    [t('slashCmd.session.usage.rowTotalTokens'), f(r.total)],
    [t('slashCmd.session.usage.rowApiCalls'), f(r.calls)]
  ]

  const sections: PanelSection[] = [{ rows }]

  if (r.context_max) {
    const mark = r.context_estimated ? '~' : ''
    // A window with no occupancy reading (a switch adopts the new window before anything is counted
    // in it) reads `—`, not a fabricated `0`: `gateway/session_usage.py::tui_usage` omits them.
    sections.push({
      text: t(
        'slashCmd.session.usage.context',
        r.context_used == null ? '—' : `${mark}${f(r.context_used)}`,
        f(r.context_max),
        r.context_percent == null ? '—' : `${mark}${r.context_percent}`
      )
    })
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
