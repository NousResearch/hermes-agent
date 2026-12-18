import { useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { Input } from '@/components/ui/input'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import type { Translations } from '@/i18n/types'
import { ExternalLink } from '@/lib/external-link'
import { CloudUpload } from '@/lib/icons'
import {
  hostsFor,
  loadPublication,
  parseViewers,
  PUBLICATION_AUDIENCES,
  type PublicationAudience,
  type PublicationRecord,
  type PublicationView,
  refreshPublication,
  releasePublication,
  withdrawPublication
} from '@/lib/publication'

import { captureExportOwner } from './report-export-menu'

type Copy = Translations['preview']['publish']

function sizeText(bytes: number) {
  return bytes < 1024
    ? `${bytes} B`
    : bytes < 1048576
      ? `${(bytes / 1024).toFixed(1)} KB`
      : `${(bytes / 1048576).toFixed(1)} MB`
}

function errorText(error: unknown) {
  return error instanceof Error ? error.message : String(error)
}

function RecordStatus({ changed, copy, record }: { changed: boolean; copy: Copy; record: PublicationRecord }) {
  const live = record.state === 'live'

  return (
    <div
      className="grid gap-1 rounded-md border border-border/70 bg-muted/30 p-2 text-xs"
      data-testid="publication-record"
    >
      <div className="flex items-center gap-2">
        <span
          className={
            live
              ? 'rounded bg-emerald-600/15 px-1.5 font-bold text-emerald-700 dark:text-emerald-400'
              : 'rounded bg-muted px-1.5 font-bold'
          }
          data-state={live ? (changed ? 'draft' : 'live') : 'withdrawn'}
        >
          {live ? (changed ? copy.draftBadge : copy.liveBadge) : copy.withdrawnBadge}
        </span>
        <span className="text-muted-foreground">
          {copy.recordLine(record.host_display, record.revision, copy.audiences[record.audience])}
        </span>
      </div>
      {live && (
        <ExternalLink className="break-all text-primary underline-offset-2 hover:underline" href={record.url}>
          {record.url}
        </ExternalLink>
      )}
      {record.viewers?.length > 0 && (
        <span className="text-muted-foreground">{copy.viewersLine(record.viewers.join(', '))}</span>
      )}
      {live && changed && <span className="text-amber-700 dark:text-amber-400">{copy.draftNote(record.revision)}</span>}
      {!live && <span className="text-muted-foreground">{copy.withdrawnNote}</span>}
      {record.last_error && <span className="text-destructive">{copy.lastError(record.last_error)}</span>}
    </div>
  )
}

/** Publish a previewed app for an explicit audience, then release updates to the same link or withdraw it.
 *  Only audiences an installed host enforces can be chosen; the private preview stays the fallback. */
export function PublishMenu({ filePath, sessionId }: { filePath: string; sessionId?: string }) {
  const { t } = useI18n()
  const copy = t.preview.publish
  const [open, setOpen] = useState(false)
  const [view, setView] = useState<PublicationView | null>(null)
  const [problem, setProblem] = useState('')
  const [busy, setBusy] = useState(false)
  const [audience, setAudience] = useState<PublicationAudience | null>(null)
  const [host, setHost] = useState('')
  const [viewers, setViewers] = useState('')
  const owner = useRef(captureExportOwner(sessionId))
  const generation = useRef(0)

  const load = () => {
    const request = ++generation.current
    owner.current = captureExportOwner(sessionId)
    setProblem('')
    loadPublication(filePath, owner.current.scope).then(
      next => {
        if (request !== generation.current) {
          return
        }

        setView(next)
        const live = next.record?.state === 'live' ? next.record : null
        setAudience(live ? live.audience : null)
        setHost(live ? live.host : '')
        setViewers(live ? live.viewers.join(', ') : '')
      },
      (error: unknown) => request === generation.current && setProblem(errorText(error))
    )
  }

  const act = async (step: () => Promise<PublicationRecord>) => {
    setBusy(true)
    setProblem('')

    try {
      await step()
    } catch (error) {
      setProblem(errorText(error))
    } finally {
      setBusy(false)
      load()
    }
  }

  const scope = () => owner.current.scope
  const record = view?.record ?? null
  const live = record?.state === 'live' ? record : null
  const offered = audience && view ? hostsFor(view.hosts, audience) : []
  const chosenHost = offered.find(h => h.name === host) ?? (offered.length === 1 ? offered[0] : undefined)
  const viewerList = parseViewers(viewers)
  const ready = Boolean(audience && chosenHost && (audience !== 'named_people' || viewerList.length))
  const isUpdate = Boolean(live && chosenHost && live.host === chosenHost.name)

  return (
    <Dialog
      onOpenChange={next => {
        setOpen(next)
        next && load()
      }}
      open={open}
    >
      <Tip label={copy.tip}>
        <button
          className="flex items-center gap-1 text-[0.625rem] font-bold text-muted-foreground underline-offset-4 transition-colors hover:text-foreground"
          data-testid="publish-trigger"
          onClick={() => {
            setOpen(true)
            load()
          }}
          type="button"
        >
          <CloudUpload className="size-3" />
          {copy.button}
        </button>
      </Tip>
      <DialogContent className="max-w-lg" data-testid="publish-dialog">
        <DialogHeader>
          <DialogTitle>{copy.title}</DialogTitle>
          <DialogDescription>{copy.description}</DialogDescription>
        </DialogHeader>
        {!view && !problem && <p className="text-xs text-muted-foreground">{copy.loading}</p>}
        {view && (
          <div className="grid gap-3 text-sm">
            {record && <RecordStatus changed={view.changed} copy={copy} record={record} />}
            {view.hosts.length === 0 ? (
              <p className="rounded-md border border-dashed border-border p-2 text-xs" data-testid="publish-no-host">
                {copy.noHost}
              </p>
            ) : (
              <fieldset className="grid gap-1" data-testid="publish-audiences">
                <legend className="mb-1 text-xs font-semibold">{copy.audienceLegend}</legend>
                {PUBLICATION_AUDIENCES.map(option => {
                  const hosts = hostsFor(view.hosts, option)

                  return (
                    <label
                      className={`flex items-start gap-2 rounded px-1 py-0.5 text-xs ${hosts.length ? 'cursor-pointer' : 'opacity-55'}`}
                      data-audience={option}
                      key={option}
                    >
                      <input
                        checked={audience === option}
                        disabled={!hosts.length || busy}
                        name="publish-audience"
                        onChange={() => {
                          setAudience(option)
                          setHost(hosts[0]?.name ?? '')
                        }}
                        type="radio"
                      />
                      <span className="grid">
                        <span className="font-medium">{copy.audiences[option]}</span>
                        <span className="text-muted-foreground">
                          {hosts.length ? copy.enforcedBy(hosts.map(h => h.display_name).join(', ')) : copy.notEnforced}
                        </span>
                      </span>
                    </label>
                  )
                })}
              </fieldset>
            )}
            {offered.length > 1 && (
              <fieldset className="grid gap-1">
                <legend className="mb-1 text-xs font-semibold">{copy.hostLegend}</legend>
                {offered.map(option => (
                  <label className="flex items-center gap-2 text-xs" key={option.name}>
                    <input
                      checked={chosenHost?.name === option.name}
                      name="publish-host"
                      onChange={() => setHost(option.name)}
                      type="radio"
                    />
                    {option.display_name}
                  </label>
                ))}
              </fieldset>
            )}
            {audience === 'named_people' && (
              <label className="grid gap-1 text-xs">
                <span className="font-semibold">{copy.viewersLabel}</span>
                <Input
                  data-testid="publish-viewers"
                  onChange={event => setViewers(event.target.value)}
                  placeholder={copy.viewersPlaceholder}
                  value={viewers}
                />
              </label>
            )}
            {chosenHost && (
              <p className="rounded-md bg-muted/40 p-2 text-xs" data-testid="publish-disclosure">
                {copy.disclosure(view.upload.files, sizeText(view.upload.bytes), view.upload.path, chosenHost.host)}{' '}
                {chosenHost.uploads}
              </p>
            )}
            {problem && (
              <p className="text-xs text-destructive" data-testid="publish-error" role="alert">
                {problem}
              </p>
            )}
            <div className="flex flex-wrap justify-end gap-2">
              {live && (
                <>
                  <Button
                    disabled={busy}
                    onClick={() => void act(() => refreshPublication(filePath, scope()))}
                    size="sm"
                    variant="ghost"
                  >
                    {copy.checkStatus}
                  </Button>
                  <Button
                    data-testid="publish-withdraw"
                    disabled={busy}
                    onClick={() => void act(() => withdrawPublication(filePath, scope()))}
                    size="sm"
                    variant="outline"
                  >
                    {copy.withdraw}
                  </Button>
                </>
              )}
              {view.hosts.length > 0 && (
                <Button
                  data-testid="publish-release"
                  disabled={!ready || busy}
                  onClick={() =>
                    audience &&
                    chosenHost &&
                    void act(() =>
                      releasePublication(
                        filePath,
                        { audience, host: chosenHost.name, viewers: audience === 'named_people' ? viewerList : [] },
                        scope()
                      )
                    )
                  }
                  size="sm"
                >
                  {busy ? copy.working : isUpdate ? copy.releaseUpdate : copy.publish}
                </Button>
              )}
            </div>
          </div>
        )}
        {!view && problem && (
          <p className="text-xs text-destructive" role="alert">
            {copy.loadFailed(problem)}
          </p>
        )}
      </DialogContent>
    </Dialog>
  )
}
