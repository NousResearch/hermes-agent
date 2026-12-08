/** `/insights` on both gateway shapes. The shared (canonical) owner answers `insights.get` with
 *  `agent/insights.py::InsightsEngine.generate()` — the same report main's `/insights` prints — and
 *  Ink draws it as a panel. An older/attached sidecar has no such verb, so it keeps main's sidecar
 *  behaviour: `slash.exec` runs the classic CLI helper and its text is paged, with the same refusal
 *  wording the generic slash-command fallback gives.
 */

import type { SlashExecResponse } from '@hermes/shared/gateway-types'

import { t } from '../../../i18n/runtime.js'
import { asRpcResult } from '../../../lib/rpc.js'
import { describeSlashExecError, isUnsupportedCommand } from '../../userMessages.js'
import { type InsightsReport, insightsSections, parseInsightsArg } from '../insightsPanel.js'
import type { SlashRunCtx } from '../types.js'

/** `insights.get`'s result (`tui_gateway/contracts/tools_commands.py::InsightsGetResult`). */
interface InsightsGetResult {
  days?: number
  messages?: number
  report?: InsightsReport | null
  sessions?: number
}

/** The canonical verb, rendered as main's report. */
export function canonicalInsights(arg: string, ctx: SlashRunCtx) {
  const { days, invalid, source } = parseInsightsArg(arg)

  if (invalid) {
    ctx.transcript.sys(t('slashCmd.session.insights.invalidDays', invalid))

    return
  }

  const params: Record<string, unknown> = { days }

  if (source) {
    params.source = source
  }

  void ctx.gateway.gw
    .request<InsightsGetResult>('insights.get', params)
    .then(raw => {
      if (ctx.stale()) {
        return
      }

      const report = asRpcResult<InsightsGetResult>(raw)?.report

      // main prints one line and stops when the window holds no sessions.
      if (!report || report.empty) {
        ctx.transcript.sys(
          t('slashCmd.session.insights.empty', String(report?.days ?? days), String(report?.source_filter ?? source))
        )

        return
      }

      ctx.transcript.panel(t('slashCmd.session.insights.title'), insightsSections(report))
    })
    .catch(ctx.guardedErr)
}

/** The classic CLI helper's text over `slash.exec`, shown the way the generic fallback showed it:
 *  a long reply opens the pager, a short one is a system line. */
export function legacyInsights(arg: string, cmd: string, ctx: SlashRunCtx) {
  const { days, invalid, source } = parseInsightsArg(arg)

  if (invalid) {
    ctx.transcript.sys(t('slashCmd.session.insights.invalidDays', invalid))

    return
  }

  ctx.gateway.gw
    .request<SlashExecResponse>('slash.exec', { command: cmd.slice(1), session_id: ctx.sid })
    .then(r => {
      if (ctx.stale()) {
        return
      }

      const body = r?.output || t('slashCmd.session.insights.empty', String(days), source)
      const text = r?.warning ? `${t('slashCmd.ops.slashWorker.warning', r.warning)}\n${body}` : body
      const long = text.length > 180 || text.split('\n').filter(Boolean).length > 2

      long ? ctx.transcript.page(text, t('slashCmd.session.insights.title')) : ctx.transcript.sys(text)
    })
    .catch((e: unknown) => {
      if (ctx.stale()) {
        return
      }

      // A "slash.exec does not own this" refusal reads as the refusal; a helper timeout/crash is
      // named as itself, with the command in the sentence (the owner's wording).
      ctx.transcript.sys(
        isUnsupportedCommand(e)
          ? describeSlashExecError('insights', e)
          : `error: ${describeSlashExecError('insights', e)}`
      )
    })
}
