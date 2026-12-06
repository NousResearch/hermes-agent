import type { SessionMessage } from '@/types/hermes'

export interface ScheduledReportContent {
  title: string
  body: string
  diagnostics?: string
}

/** Legacy mirrors lost metadata at persistence. This exact prefix selects
 * presentation only: it authenticates no sender and changes no message role. */
export function legacyCronReport(text: string): ScheduledReportContent | null {
  const match = /^\[Cron delivery: ([^\r\n]+)\]\r?\n([\s\S]+)$/.exec(text)

  return match ? { title: match[1], body: match[2] } : null
}

/** Failed runs and delegation batches remain diagnostics, not successful reports. */
export function scheduledReportField(message: SessionMessage): { scheduledReport?: ScheduledReportContent } {
  if (message.display_kind !== 'async_delegation_complete' || typeof message.content !== 'string') {
    return {}
  }

  const text = message.content
  const boundary = text.startsWith('[ASYNC DELEGATION COMPLETE') ? /^--- RESULT ---\r?\n/m.exec(text) : null
  const result = boundary ? text.slice(boundary.index + boundary[0].length) : text
  const match =
    /^Cron job '([^\r\n]+)' \([^\r\n]+\) finished its manual run\.\r?\nResult: ok\r?\n[\s\S]*?^--- JOB OUTPUT ---\r?\n([\s\S]+)$/m.exec(
      result
    )

  if (!match || match.index !== 0) {
    return {}
  }

  return {
    scheduledReport: {
      title: match[1],
      body: match[2].replace(/\nFull live transcript \(complete tool\/assistant trace\): [^\n]*\n*$/, '').trim(),
      diagnostics: result.slice(0, result.indexOf('--- JOB OUTPUT ---')).trim()
    }
  }
}
