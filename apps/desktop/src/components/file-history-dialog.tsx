import { useStore } from '@nanostores/react'
import { type ReactNode, useCallback, useEffect, useRef, useState } from 'react'

import { agentSettingsSubpageHref } from '@/app/agent-settings/settings-routes'
import { MarkdownPreview, SourceView } from '@/app/chat/right-rail/preview-file'
import { FileDiffPanel } from '@/components/chat/diff-lines'
import { PageLoader } from '@/components/page-loader'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { ConfirmDialog } from '@/components/ui/confirm-dialog'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle
} from '@/components/ui/dialog'
import { EmptyState } from '@/components/ui/empty-state'
import { ErrorBanner } from '@/components/ui/error-state'
import { RowButton } from '@/components/ui/row-button'
import { SegmentedControl } from '@/components/ui/segmented-control'
import { useI18n } from '@/i18n'
import type { Translations } from '@/i18n/types'
import { gatewayRefusalDetail, isMissingRpcMethod, isOutOfSyncRpcParams } from '@/lib/gateway-rpc'
import { shikiLanguageForFilename } from '@/lib/markdown-code'
import { canSaveVersion, saveVersionCopy, versionCopyName } from '@/lib/save-file-version'
import { formatDateTime, relativeTime } from '@/lib/time'
import { cn } from '@/lib/utils'
import {
  $fileHistoryTarget,
  closeFileHistory,
  fetchFileHistory,
  type FileHistory,
  FileHistoryNoSessionError,
  type FileHistoryTarget,
  type FileVersion,
  type FileVersionPreview,
  hasUnsavedEdits,
  restoreFileVersion
} from '@/store/file-history'
import { $previewTabs } from '@/store/preview'
import { $dirtyPreviewUrls } from '@/store/preview-edit'
import { requestRoute, SAFETY_SETTINGS_ROUTE } from '@/store/recovery-requests'
import { isSessionNotFoundError } from '@/store/session-gone-latch'
import { isSessionOwnerResolutionError } from '@/store/session-owner-resolution'
import type { SessionOwnerScope } from '@/store/session-request-router'

type Copy = Translations['preview']['versionHistory']
type Blocked = 'disabled' | 'empty' | 'no-session' | 'sandbox' | 'unsupported'
type View = 'diff' | 'rendered' | 'source'

type Load = { kind: 'error'; message: string } | { kind: 'loading' } | { kind: 'ready' } | { kind: Blocked }

interface Notice {
  kind: 'conflict' | 'failed' | 'restored' | 'saved'
  text: string
}

/** What the open comparison showed. A restore acts on exactly this, whatever loads meanwhile. */
interface Compared {
  currentHash: string
  hash: string
  preview: FileVersionPreview
}

const RASTER_DATA_URL = /^data:image\/(?:avif|bmp|gif|jpeg|png|webp|x-icon|vnd\.microsoft\.icon)[;,]/i

/** A refusal's message is only a code; its detail is the sentence. */
const errorText = (error: unknown) =>
  gatewayRefusalDetail(error) || (error instanceof Error ? error.message : String(error))

function loadFailure(error: unknown): Load {
  if (isMissingRpcMethod(error) || isOutOfSyncRpcParams(errorText(error))) {
    return { kind: 'unsupported' }
  }

  if (error instanceof Error && error.message === 'unsupported_terminal_backend') {
    return { kind: 'sandbox' }
  }

  return error instanceof FileHistoryNoSessionError ||
    isSessionOwnerResolutionError(error) ||
    isSessionNotFoundError(error)
    ? { kind: 'no-session' }
    : { kind: 'error', message: errorText(error) }
}

/** The checkpoint store's reasons are fixed English markers; anything else is shown as stored. */
function reasonText(copy: Copy, reason: string): string {
  const command = /^before terminal: ([\s\S]+)/.exec(reason)

  if (command) {
    return copy.beforeCommand(command[1]!)
  }

  if (/^before \w+$/.test(reason)) {
    return copy.beforeEdit
  }

  return reason.startsWith('pre-rollback snapshot') ? copy.beforeRestore : reason === 'auto' ? '' : reason
}

function checkpointSettingsRoute(owner: SessionOwnerScope): string {
  if (!owner) {
    return `${SAFETY_SETTINGS_ROUTE}&page=checkpoints&field=checkpoints.enabled`
  }

  const agent =
    typeof owner === 'string'
      ? { profile: owner }
      : { connectionId: owner.connectionId, profile: owner.targetProfile ?? owner.profile }

  return `${agentSettingsSubpageHref(agent, 'safety', 'checkpoints')}&field=checkpoints.enabled`
}

/** Loads the list, then the selected version. Only the newest request may write. */
function useFileHistory(target: FileHistoryTarget) {
  const [load, setLoad] = useState<Load>({ kind: 'loading' })
  const [history, setHistory] = useState<FileHistory | null>(null)
  const [selected, setSelected] = useState<null | string>(null)
  const [compared, setCompared] = useState<Compared | null>(null)
  const [previewError, setPreviewError] = useState<null | string>(null)
  const latest = useRef(0)

  const select = useCallback(
    async (hash: string) => {
      const seq = ++latest.current
      setSelected(hash)
      setCompared(null)
      setPreviewError(null)

      try {
        const next = await fetchFileHistory(target, hash)

        if (seq === latest.current) {
          setHistory(next)
          setCompared({ currentHash: next.current_hash, hash, preview: next.preview ?? {} })
        }
      } catch (error) {
        if (seq === latest.current) {
          setPreviewError(errorText(error))
        }
      }
    },
    [target]
  )

  /** Read the list again and compare with `prefer(list)`. A new checkpoint can rename every version,
   *  so a hash from before a restore is only good if the new list still has it. */
  const reload = useCallback(
    async (prefer?: (next: FileHistory) => string | undefined): Promise<FileHistory | null> => {
      const seq = ++latest.current
      setCompared(null)
      setPreviewError(null)

      try {
        const next = await fetchFileHistory(target)

        if (seq !== latest.current) {
          return next
        }

        const wanted = prefer?.(next)

        const first =
          next.versions.find(version => version.hash === wanted) ??
          next.versions.find(version => version.hash !== next.matches) ??
          next.versions[0]

        setHistory(next)
        setLoad({ kind: first ? 'ready' : next.enabled ? 'empty' : 'disabled' })

        if (first) {
          void select(first.hash)
        }

        return next
      } catch (error) {
        if (seq === latest.current) {
          setLoad(loadFailure(error))
        }

        return null
      }
    },
    [select, target]
  )

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- a request counter, not a mirrored value
  useEffect(() => {
    void reload()

    return () => {
      latest.current += 1
    }
  }, [reload])

  return { compared, history, load, previewError, reload, select, selected }
}

function VersionRow({
  current,
  onSelect,
  selected,
  version
}: {
  current: boolean
  onSelect: () => void
  selected: boolean
  version: FileVersion
}) {
  const { locale, t } = useI18n()
  const copy = t.preview.versionHistory
  const at = version.timestamp * 1000
  const reason = reasonText(copy, version.reason)

  return (
    <RowButton
      aria-pressed={selected}
      className={cn(
        'grid w-full shrink-0 cursor-pointer gap-0.5 rounded-md px-2.5 py-2 text-start transition-colors focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-ring',
        selected ? 'bg-(--ui-row-active-background)' : 'hover:bg-(--ui-row-hover-background)'
      )}
      data-current={current || undefined}
      data-hash={version.hash}
      data-testid="file-history-version"
      onClick={onSelect}
    >
      <span className="flex items-center gap-2">
        <span className="min-w-0 flex-1 truncate font-medium text-foreground">
          {formatDateTime(new Date(at), locale)}
        </span>
        {current && <Badge>{copy.current}</Badge>}
      </span>
      <span className="truncate text-xs text-muted-foreground" dir="auto">
        {[relativeTime(at, Date.now(), locale), reason].filter(Boolean).join(' · ')}
      </span>
    </RowButton>
  )
}

function versionViews({ diff, text }: FileVersionPreview, language: string, labels: Translations['preview']) {
  const views: { id: View; label: string }[] = []

  if (diff?.trim()) {
    views.push({ id: 'diff', label: labels.versionHistory.changes })
  }

  if (text !== undefined) {
    if (language === 'markdown') {
      views.push({ id: 'rendered', label: labels.renderedPreview })
    }

    views.push({ id: 'source', label: labels.source })
  }

  return views
}

function rasterPreview(image?: string) {
  return image && RASTER_DATA_URL.test(image) ? image : null
}

function VersionPreview({ path, preview }: { path: string; preview: FileVersionPreview }) {
  const { t } = useI18n()
  const copy = t.preview.versionHistory
  const [picked, setPicked] = useState<null | View>(null)
  const { diff, text } = preview
  const language = shikiLanguageForFilename(path) || 'text'
  const image = rasterPreview(preview.image)
  const views = versionViews(preview, language, t.preview)

  const view = image ? undefined : (views.find(({ id }) => id === picked) ?? views[0])?.id
  let body: ReactNode

  if (image) {
    body = (
      <div className="grid h-full place-items-center p-4">
        <img alt={path} className="max-h-full max-w-full rounded-md object-contain" draggable={false} src={image} />
      </div>
    )
  } else if (view === 'diff') {
    body = (
      <FileDiffPanel
        className="mx-0 mb-0 h-full max-h-none"
        diff={diff ?? ''}
        fullText={text}
        path={path}
        showLineNumbers
      />
    )
  } else if (view === 'rendered') {
    body = <MarkdownPreview text={text ?? ''} />
  } else if (view === 'source') {
    body = <SourceView language={language} text={text ?? ''} />
  } else {
    // A sentence from the gateway helps; a bare reason code does not.
    body = (
      <EmptyState
        className="h-full px-6"
        description={preview.unavailable?.includes(' ') ? preview.unavailable : undefined}
        title={copy.unavailable}
      />
    )
  }

  return (
    <div
      className="flex min-h-0 flex-1 flex-col"
      data-preview-mode={image ? 'image' : (view ?? 'unavailable')}
      data-testid="file-history-preview"
    >
      {views.length > 0 && !image && (
        <div className="flex shrink-0 flex-wrap items-center gap-x-3 gap-y-1 border-b border-border/40 px-3 py-1.5">
          <SegmentedControl onChange={setPicked} options={views} sizing="content" value={view ?? 'source'} />
          <span className="min-w-0 flex-1 text-xs text-muted-foreground">
            {view === 'diff' ? copy.changesHint : diff === '' ? copy.same : preview.unavailable}
          </span>
        </div>
      )}
      <div className="min-h-0 flex-1 overflow-auto" data-seen-root="">
        {body}
      </div>
    </div>
  )
}

function BlockedState({ kind, target }: { kind: Blocked; target: FileHistoryTarget }) {
  const copy = useI18n().t.preview.versionHistory

  const [title, description] = {
    disabled: [copy.disabledTitle, copy.disabledBody],
    empty: [copy.emptyTitle, copy.emptyBody],
    'no-session': [copy.noSessionTitle, copy.noSessionBody],
    sandbox: [copy.sandboxTitle, copy.sandboxBody],
    unsupported: [copy.unsupportedTitle, copy.unsupportedBody]
  }[kind] as [string, string]

  return (
    <EmptyState
      action={
        kind === 'disabled' && (
          <Button
            data-testid="file-history-open-settings"
            onClick={() => {
              closeFileHistory()
              requestRoute(checkpointSettingsRoute(target.owner))
            }}
            type="button"
            variant="secondary"
          >
            {copy.openSettings}
          </Button>
        )
      }
      description={description}
      title={title}
    />
  )
}

function NoticeLine({ notice }: { notice: Notice }) {
  const done = notice.kind === 'restored' || notice.kind === 'saved'

  return (
    <p
      className={cn(
        'text-xs',
        done ? 'text-foreground' : notice.kind === 'conflict' ? 'text-ds-warning' : 'text-destructive'
      )}
      data-kind={notice.kind}
      data-testid="file-history-notice"
      role={done ? 'status' : 'alert'}
    >
      {notice.text}
    </p>
  )
}

/** Saves the compared version as a file of its own. A version without a whole preview has no bytes here to save. */
function SaveCopyButton({
  compared,
  history,
  name,
  onNotice
}: {
  compared: Compared
  history: FileHistory | null
  name: string
  onNotice: (notice: Notice | null) => void
}) {
  const { locale, t } = useI18n()
  const copy = t.preview.versionHistory
  const at = history?.versions.find(version => version.hash === compared.hash)?.timestamp

  if (at === undefined || !canSaveVersion(compared.preview)) {
    return null
  }

  const save = async () => {
    onNotice(null)

    try {
      if (await saveVersionCopy(versionCopyName(name, at), compared.preview)) {
        onNotice({ kind: 'saved', text: copy.copySaved(formatDateTime(new Date(at * 1000), locale)) })
      }
    } catch (error) {
      onNotice({ kind: 'failed', text: copy.copyFailed(errorText(error)) })
    }
  }

  return (
    <Button data-testid="file-history-save-copy" onClick={() => void save()} type="button" variant="secondary">
      {copy.saveCopy}
    </Button>
  )
}

function isBlocked(kind: Load['kind']): kind is Blocked {
  return kind !== 'ready' && kind !== 'loading' && kind !== 'error'
}

function FileHistoryBody({ target }: { target: FileHistoryTarget }) {
  const { locale, t } = useI18n()
  const copy = t.preview.versionHistory
  const { compared, history, load, previewError, reload, select, selected } = useFileHistory(target)
  const [asked, setAsked] = useState<Compared | null>(null)
  const [restoring, setRestoring] = useState(false)
  const [notice, setNotice] = useState<Notice | null>(null)
  const unsaved = hasUnsavedEdits(target.path, useStore($dirtyPreviewUrls), useStore($previewTabs))
  const isCurrent = (hash: string) => hash === history?.matches

  const when = (hash: string) => {
    const version = history?.versions.find(item => item.hash === hash)

    return version ? formatDateTime(new Date(version.timestamp * 1000), locale) : ''
  }

  const restore = async ({ currentHash, hash }: Compared) => {
    const time = when(hash)
    setRestoring(true)
    setNotice(null)

    const outcome = await restoreFileVersion(target, hash, currentHash)

    // The comparison is out of date either way; the new digest also tells a conflict from other refusals.
    const fresh =
      outcome.kind === 'unsaved' ? null : await reload(next => (outcome.kind === 'restored' ? next.matches : hash))

    if (outcome.kind === 'restored') {
      setNotice({ kind: 'restored', text: copy.restored(time) })
    } else if (outcome.kind === 'failed') {
      setNotice(
        fresh && fresh.current_hash !== currentHash
          ? { kind: 'conflict', text: copy.conflict }
          : { kind: 'failed', text: copy.restoreFailed(outcome.reason) }
      )
    }

    setRestoring(false)
  }

  const ready = load.kind === 'ready' && history
  const canRestore = compared && !isCurrent(compared.hash) && !restoring && !unsaved

  return (
    <>
      <DialogHeader className="pe-8">
        <DialogTitle>{copy.title}</DialogTitle>
        <DialogDescription className="truncate" dir="ltr">
          {target.path}
        </DialogDescription>
      </DialogHeader>

      <div className="grid gap-3" data-file-history-state={load.kind}>
        {load.kind === 'loading' && (
          <div className="relative h-48">
            <PageLoader label={copy.loading} />
          </div>
        )}
        {load.kind === 'error' && (
          <>
            <ErrorBanner>{copy.loadFailed(load.message)}</ErrorBanner>
            <Button className="justify-self-start" onClick={() => void reload()} type="button" variant="secondary">
              {copy.retry}
            </Button>
          </>
        )}
        {isBlocked(load.kind) && <BlockedState kind={load.kind} target={target} />}

        {ready && (
          <div className="grid h-[min(56vh,34rem)] grid-cols-[15rem_minmax(0,1fr)] gap-3 max-sm:h-[60vh] max-sm:grid-cols-1 max-sm:grid-rows-[9rem_minmax(0,1fr)]">
            <div aria-label={copy.title} className="flex min-h-0 flex-col gap-0.5 overflow-y-auto" role="group">
              {history.versions.map(version => (
                <VersionRow
                  current={isCurrent(version.hash)}
                  key={version.hash}
                  onSelect={() => {
                    setNotice(null)
                    void select(version.hash)
                  }}
                  selected={version.hash === selected}
                  version={version}
                />
              ))}
            </div>
            <div className="flex min-h-0 min-w-0 flex-col overflow-hidden rounded-md border border-border/60">
              {previewError ? (
                <div className="grid gap-3 p-3">
                  <ErrorBanner>{copy.loadFailed(previewError)}</ErrorBanner>
                  <Button
                    className="justify-self-start"
                    onClick={() => void reload()}
                    type="button"
                    variant="secondary"
                  >
                    {copy.retry}
                  </Button>
                </div>
              ) : compared ? (
                <VersionPreview key={compared.hash} path={target.path} preview={compared.preview} />
              ) : (
                <div className="relative flex-1">
                  <PageLoader label={copy.loading} />
                </div>
              )}
            </div>
          </div>
        )}
        {ready && unsaved && (
          <p className="text-xs text-ds-warning" data-testid="file-history-unsaved" role="alert">
            {copy.unsaved}
          </p>
        )}
        {notice && <NoticeLine notice={notice} />}
      </div>

      <DialogFooter>
        <Button onClick={closeFileHistory} type="button" variant="secondary">
          {t.common.close}
        </Button>
        {compared && <SaveCopyButton compared={compared} history={history} name={target.name} onNotice={setNotice} />}
        {ready && (
          <Button
            data-testid="file-history-restore"
            disabled={!canRestore}
            onClick={() => setAsked(compared)}
            type="button"
          >
            {restoring ? copy.restoring : copy.restore}
          </Button>
        )}
      </DialogFooter>

      <ConfirmDialog
        confirmLabel={copy.restore}
        description={asked ? copy.confirmBody(when(asked.hash)) : ''}
        destructive
        dismissOnConfirm
        onClose={() => setAsked(null)}
        onConfirm={() => {
          if (asked) {
            void restore(asked)
          }
        }}
        open={asked !== null}
        title={copy.confirmTitle(target.name)}
      />
    </>
  )
}

/** Versions of one file: compare each with the file on disk, then put one back after a confirmation. */
export function FileHistoryDialog() {
  const target = useStore($fileHistoryTarget)

  return (
    <Dialog onOpenChange={open => !open && closeFileHistory()} open={target !== null}>
      <DialogContent
        className="max-w-5xl"
        data-testid="file-history-dialog"
        onOpenAutoFocus={event => {
          // The dialog itself, not its Close button, whose tooltip would open with it.
          event.preventDefault()

          if (event.currentTarget instanceof HTMLElement) {
            event.currentTarget.focus()
          }
        }}
      >
        {target && <FileHistoryBody target={target} />}
      </DialogContent>
    </Dialog>
  )
}

export default FileHistoryDialog
