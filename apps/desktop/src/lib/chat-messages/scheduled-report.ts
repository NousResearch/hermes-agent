import type { SessionMessage } from '@/types/hermes'

import { parseDisplayMetadata } from './text-coerce'

export interface ScheduledReportContent {
  title: string
  body: string
  diagnostics?: string
}

/** Legacy mirrors lost metadata at persistence. This exact prefix selects
 * presentation only: it authenticates no sender and changes no message role. */
export function legacyCronReport(text: string, hasAttachments = false): ScheduledReportContent | null {
  const match = /^\[Cron delivery: ([^\r\n]+)\](?:\r?\n([\s\S]*))?$/.exec(text)

  if (!match) {
    return null
  }

  const body = match[2] ?? ''

  return body.length > 0 || hasAttachments ? { title: match[1], body } : null
}

/** Failed runs and delegation batches remain diagnostics, not successful reports. */
export function scheduledReportField(message: SessionMessage): { scheduledReport?: ScheduledReportContent } {
  if (typeof message.content !== 'string') {
    return {}
  }

  if (message.role === 'assistant') {
    const meta = parseDisplayMetadata(message.display_metadata)

    if (meta?.mirror_source === 'cron') {
      if (!message.content.trim()) {
        return {}
      }

      const rawTitle = typeof meta.cron_job_name === 'string' ? meta.cron_job_name.trim() : ''

      return {
        scheduledReport: {
          title: rawTitle || 'Scheduled report',
          body: message.content
        }
      }
    }
  }

  if (message.display_kind !== 'async_delegation_complete') {
    return {}
  }

  const text = message.content
  const boundary = text.startsWith('[ASYNC DELEGATION COMPLETE') ? /^--- RESULT ---\r?\n/m.exec(text) : null
  const result = boundary ? text.slice(boundary.index + boundary[0].length) : text

  if (!result.startsWith("Cron job '")) {
    return {}
  }

  const match =
    /^(Cron job '([^\r\n]+)' \([^\r\n]+\) finished its manual run\.\r?\nResult: ok\r?\n[\s\S]*?)^--- JOB OUTPUT ---\r?\n([\s\S]+)$/m.exec(
      result
    )

  if (!match || match.index !== 0) {
    return {}
  }

  const body = match[3]
    .replace(/\r?\nFull live transcript \(complete tool\/assistant trace\): [^\r\n]*(?:\r?\n)*$/, '')
    .trim()

  if (!body) {
    return {}
  }

  return {
    scheduledReport: {
      title: match[2],
      body,
      diagnostics: match[1].trim()
    }
  }
}
