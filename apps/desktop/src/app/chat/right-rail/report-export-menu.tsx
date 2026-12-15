import { useRef, useState } from 'react'

import {
  DropdownMenu,
  DropdownMenuCheckboxItem,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import type { Translations } from '@/i18n/types'
import {
  desktopFsSessionOwner,
  type DesktopFsSessionScope,
  revealDesktopPath,
  shouldOfferLocalReveal
} from '@/lib/desktop-fs'
import { Download } from '@/lib/icons'
import { normalizeOrLocalPreviewTarget } from '@/lib/local-preview'
import { isUnsupportedRenameRouteError as isMissingRouteError } from '@/lib/remote-fs-rename'
import {
  exportReport,
  preflightReportExport,
  REPORT_FORMATS,
  type ReportExportResult,
  type ReportFormat,
  type ReportFormatTable,
  summarizeReportExport
} from '@/lib/report-export'
import { notify, notifyError } from '@/store/notifications'
import { openPreview } from '@/store/preview'

type Copy = Translations['preview']['reportExport']

type Preflight = { kind: 'error'; message: string } | { kind: 'loading' } | { kind: 'ready'; formats: ReportFormatTable }

function reasonText(copy: Copy, reason?: string) {
  return (reason && copy.reasons[reason as keyof Copy['reasons']]) || reason || ''
}

function basename(path: string) {
  return path.split(/[\\/]/).pop() || path
}

/** The session and connection an export ran under, captured before the request is sent. */
interface ExportOwner {
  fromDocument: boolean
  scope: DesktopFsSessionScope & { owner: { connectionId?: string; profile?: string } }
}

export function captureExportOwner(scope: DesktopFsSessionScope): ExportOwner {
  return { fromDocument: Boolean(scope.owner), scope: { ...scope, owner: desktopFsSessionOwner(scope) } }
}

/** Open an exported file on the host that wrote it, even if the window has moved to another gateway. */
export async function openExported(path: string, { fromDocument, scope }: ExportOwner) {
  const target = await normalizeOrLocalPreviewTarget(path, null, scope)

  if (target) {
    // The pane reads the file again. A stored session alone may not identify the card's gateway.
    openPreview(
      fromDocument ? { ...target, documentScope: scope } : target,
      scope.sessionId ?? undefined,
      undefined,
      scope.owner.profile ?? null,
      scope.owner.connectionId ?? null
    )
  }
}

function announce(
  copy: Copy,
  requested: ReportFormat[],
  result: ReportExportResult,
  owner: ExportOwner,
  offered?: ReportFormatTable
) {
  const summary = summarizeReportExport(requested, result, offered)
  const written = [...summary.written, ...summary.unverified]
  const files = written.map(format => basename(result.outputs?.[format]?.path || '')).join(', ')
  // Word has no built-in preview; give its exact location even on a remote gateway.
  const opened = result.outputs?.pdf?.path || result.outputs?.md?.path
  const lines = [copy.doneMessage(files, opened ? basename(result.out_dir) : result.out_dir)]

  if (summary.skipped.length) {
    lines.push(copy.skipped(summary.skipped.map(s => `${copy.formats[s.format]} (${reasonText(copy, s.reason)})`).join('; ')))
  }

  if (summary.unverified.length) {
    lines.push(copy.unverified(summary.unverified.map(format => copy.formats[format]).join(', ')))
  }

  notify({
    kind: summary.skipped.length || summary.unverified.length ? 'warning' : 'success',
    title: copy.doneTitle,
    message: lines.join('\n'),
    ...(opened
      ? { action: { label: result.outputs?.pdf ? copy.openPdf : copy.openCopy, onClick: () => void openExported(opened, owner) } }
      : {}),
    // Only a file this machine wrote can be shown in this machine's file manager.
    ...(shouldOfferLocalReveal(owner.scope.owner.connectionId ?? null)
      ? { secondaryAction: { label: copy.showInFolder, onClick: () => void revealDesktopPath(result.out_dir) } }
      : {})
  })
}

interface ReportExportMenuProps extends DesktopFsSessionScope {
  filePath: string
  text: string
}

/** Export menu for a rendered Markdown report: says which formats this host can write before any
 *  work starts, then exports the exact text the preview showed when the menu was opened. */
export function ReportExportMenu({ filePath, text, ...scope }: ReportExportMenuProps) {
  const { t } = useI18n()
  const copy = t.preview.reportExport
  const [preflight, setPreflight] = useState<Preflight>({ kind: 'loading' })
  const [chosen, setChosen] = useState<ReportFormat[]>([])
  const [busy, setBusy] = useState(false)
  // The approved snapshot is what the user was looking at when they opened the menu.
  const snapshot = useRef<{ owner: ExportOwner; path: string; text: string } | null>(null)
  const generation = useRef(0)

  const load = () => {
    const request = ++generation.current
    const owner = captureExportOwner(scope)
    snapshot.current = { owner, path: filePath, text }
    setPreflight({ kind: 'loading' })
    preflightReportExport(filePath, owner.scope).then(
      formats => {
        if (request === generation.current) {
          setPreflight({ kind: 'ready', formats })
          setChosen(REPORT_FORMATS.filter(format => formats[format]?.available))
        }
      },
      (error: unknown) => {
        if (request === generation.current) {
          const message = isMissingRouteError(error) ? copy.unsupported : copy.preflightFailed

          setPreflight({ kind: 'error', message })
        }
      }
    )
  }

  const run = async () => {
    const formats = [...chosen]
    const approved = snapshot.current
    if (!approved) {
      return
    }

    const { owner } = approved
    setBusy(true)

    try {
      const offered = preflight.kind === 'ready' ? preflight.formats : undefined

      announce(copy, formats, await exportReport(approved.path, approved.text, formats, owner.scope), owner, offered)
    } catch (error) {
      notifyError(error, copy.failedTitle)
    } finally {
      setBusy(false)
    }
  }

  const toggle = (format: ReportFormat, on: boolean) =>
    setChosen(current => REPORT_FORMATS.filter(f => (f === format ? on : current.includes(f))))

  return (
    <DropdownMenu onOpenChange={open => open && load()}>
      <Tip label={copy.tip}>
        <DropdownMenuTrigger asChild>
          <button
            className="flex items-center gap-1 text-[0.625rem] font-bold text-muted-foreground underline-offset-4 transition-colors hover:text-foreground disabled:opacity-50"
            data-testid="report-export-trigger"
            disabled={busy}
            type="button"
          >
            <Download className="size-3" />
            {busy ? copy.exporting : copy.button}
          </button>
        </DropdownMenuTrigger>
      </Tip>
      <DropdownMenuContent align="end" className="w-72" data-testid="report-export-menu">
        <DropdownMenuLabel>{copy.title}</DropdownMenuLabel>
        <p className="px-2 pb-1.5 text-[0.6875rem] text-muted-foreground">{copy.snapshotNote}</p>
        <DropdownMenuSeparator />
        {preflight.kind === 'loading' && <p className="px-2 py-1.5 text-xs text-muted-foreground">{copy.checking}</p>}
        {preflight.kind === 'error' && <p className="px-2 py-1.5 text-xs text-destructive">{preflight.message}</p>}
        {preflight.kind === 'ready' &&
          REPORT_FORMATS.map(format => {
            const state = preflight.formats[format]

            return (
              <DropdownMenuCheckboxItem
                checked={chosen.includes(format)}
                data-format={format}
                disabled={!state?.available}
                key={format}
                onCheckedChange={on => toggle(format, on === true)}
                onSelect={event => event.preventDefault()}
              >
                <span className="flex flex-col">
                  <span>{copy.formats[format]}</span>
                  {!state?.available && (
                    <span className="text-[0.6875rem] text-muted-foreground">{reasonText(copy, state?.reason)}</span>
                  )}
                </span>
              </DropdownMenuCheckboxItem>
            )
          })}
        {preflight.kind === 'ready' && (
          <>
            <DropdownMenuSeparator />
            <DropdownMenuItem data-testid="report-export-run" disabled={!chosen.length || busy} onSelect={() => void run()}>
              <Download className="size-3.5" />
              {copy.exportAction(chosen.length)}
            </DropdownMenuItem>
          </>
        )}
      </DropdownMenuContent>
    </DropdownMenu>
  )
}