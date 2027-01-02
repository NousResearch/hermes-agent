import { desktopFsGatewayApi, type DesktopFsSessionScope } from '@/lib/desktop-fs'

/** Formats the gateway's `/api/fs/export-report` writes, in menu order. */
export const REPORT_FORMATS = ['md', 'docx', 'pdf'] as const

export type ReportFormat = (typeof REPORT_FORMATS)[number]

export interface ReportFormatAvailability {
  available: boolean
  /** Why not: `documents_env_missing`, `python_docx_missing`, `needs_word`, `libreoffice_missing`,
   *  `remote_workspace`. Unknown codes are shown as they are. */
  reason?: string
}

export type ReportFormatTable = Record<ReportFormat, ReportFormatAvailability>

export interface ReportExportOutput {
  path: string
  verified: boolean
  missing_link_targets?: string[]
  missing_quotes?: string[]
}

export interface ReportExportResult {
  ok?: boolean
  error?: string
  formats: ReportFormatTable
  out_dir: string
  outputs?: Partial<Record<ReportFormat, ReportExportOutput>>
  snapshot_sha256?: string
}

/** Which formats this file's host can write, asked before anything is written. */
export async function preflightReportExport(
  filePath: string,
  scope?: DesktopFsSessionScope
): Promise<ReportFormatTable> {
  const result = await desktopFsGatewayApi<{ formats: ReportFormatTable }>('export-report/preflight', filePath, scope)

  return result.formats
}

// The gateway runs the planner and writer sequentially (300s each). Leave another
// minute for transport so the client doesn't time out while files are still being written.
const REPORT_EXPORT_TIMEOUT_MS = 660_000

/** Export `snapshot` (the text the preview showed) next to `filePath`, in the chosen formats. */
export function exportReport(
  filePath: string,
  snapshot: string,
  formats: ReportFormat[],
  scope?: DesktopFsSessionScope
): Promise<ReportExportResult> {
  return desktopFsGatewayApi<ReportExportResult>(
    'export-report',
    filePath,
    scope,
    { content: snapshot, formats },
    { timeoutMs: REPORT_EXPORT_TIMEOUT_MS }
  )
}

export interface ReportExportSummary {
  /** Formats written whose links (and evidence quotes) reopened intact. */
  written: ReportFormat[]
  /** Formats written but whose reopen check found a lost link or quote. */
  unverified: ReportFormat[]
  /** Formats asked for but not written, with the reason code. */
  skipped: { format: ReportFormat; reason: string }[]
}

/** Fold the gateway's per-format answer into what the user is told: every requested format, plus
 *  any the menu showed as unavailable (so a missing converter is named again in the result). The
 *  gateway answers only for the formats it was asked to write, so the menu's own preflight table
 *  supplies the reason for the rest. */
export function summarizeReportExport(
  requested: ReportFormat[],
  result: ReportExportResult,
  offered?: Partial<ReportFormatTable>
): ReportExportSummary {
  const summary: ReportExportSummary = { skipped: [], unverified: [], written: [] }
  const stateOf = (format: ReportFormat) => result.formats?.[format] ?? offered?.[format]
  const relevant = REPORT_FORMATS.filter(format => requested.includes(format) || stateOf(format)?.available === false)

  for (const format of relevant) {
    const output = result.outputs?.[format]

    if (!output) {
      summary.skipped.push({ format, reason: stateOf(format)?.reason || result.error || 'not_written' })
    } else if (output.verified) {
      summary.written.push(format)
    } else {
      summary.unverified.push(format)
    }
  }

  return summary
}
