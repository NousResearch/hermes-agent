import { useNavigate } from 'react-router'

import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import type { MemorySource, MemorySourceRef, MemorySourceVersion } from '@/hermes'
import { type Translations, useI18n } from '@/i18n'
import { revealDesktopPath } from '@/lib/desktop-fs'
import { relativeTime } from '@/lib/time'
import { notifyError } from '@/store/notifications'

import { openSession } from '../open-session'

type SourceCopy = Translations['memorySource']

export interface MemorySourceView {
  label: string
  source: MemorySource | undefined
}

interface MemorySourceDialogProps {
  onClose: () => void
  view: MemorySourceView | null
}

const ORIGIN_COPY: Record<string, (copy: SourceCopy) => string> = {
  assistant_tool: copy => copy.savedInChat,
  background_review: copy => copy.savedByReview,
  journey_edit: copy => copy.editedInJourney
}

const UNAVAILABLE_COPY: Record<NonNullable<MemorySourceRef['reason']>, (copy: SourceCopy) => string> = {
  deleted: copy => copy.unavailableDeleted,
  missing: copy => copy.unavailableMissing,
  no_access: copy => copy.unavailableNoAccess,
  unreadable: copy => copy.unavailableUnreadable
}

function originLabel(origin: string, copy: SourceCopy): string {
  return (ORIGIN_COPY[origin] ?? (c => c.unrecorded))(copy)
}

function SourceRow({ copy, onClose, sourceRef }: { copy: SourceCopy; onClose: () => void; sourceRef: MemorySourceRef }) {
  const navigate = useNavigate()
  const isChat = sourceRef.kind === 'chat'
  const name = isChat ? sourceRef.title || copy.untitledChat : sourceRef.path

  const open = () => {
    if (isChat && sourceRef.session_id) {
      onClose()
      openSession(sourceRef.session_id, navigate)

      return
    }

    if (sourceRef.path) {
      void revealDesktopPath(sourceRef.path).catch(err => notifyError(err, copy.loadFailed))
    }
  }

  return (
    <li className="flex items-center gap-3 rounded-md border border-border/60 px-3 py-2">
      <div className="min-w-0 flex-1">
        <div className="text-[0.68rem] uppercase tracking-wide text-muted-foreground">{isChat ? copy.chat : copy.file}</div>
        <div className="truncate text-sm" title={name}>
          {name}
        </div>
        {!sourceRef.available ? (
          <div className="text-xs text-muted-foreground">
            {(UNAVAILABLE_COPY[sourceRef.reason ?? 'unreadable'] ?? UNAVAILABLE_COPY.unreadable)(copy)}
          </div>
        ) : null}
      </div>
      <Button disabled={!sourceRef.available} onClick={open} size="sm" variant="outline">
        {isChat ? copy.openChat : copy.revealFile}
      </Button>
    </li>
  )
}

function VersionBlock({ copy, onClose, version }: { copy: SourceCopy; onClose: () => void; version: MemorySourceVersion }) {
  const savedAt = version.saved_at ? Date.parse(version.saved_at) : NaN

  return (
    <section className="grid gap-2">
      <div className="text-sm font-medium">
        {originLabel(version.origin, copy)}
        {Number.isFinite(savedAt) ? (
          <span className="ml-2 text-xs font-normal text-muted-foreground">{relativeTime(savedAt)}</span>
        ) : null}
      </div>
      {version.sources.length ? (
        <ul className="grid gap-2">
          {version.sources.map(ref => (
            <SourceRow copy={copy} key={`${ref.kind}:${ref.session_id ?? ref.path}`} onClose={onClose} sourceRef={ref} />
          ))}
        </ul>
      ) : (
        <p className="text-xs text-muted-foreground">{copy.noSources}</p>
      )}
    </section>
  )
}

/** "Where this came from": the chat and files a memory was saved from, as checked now. */
export function MemorySourceDialog({ onClose, view }: MemorySourceDialogProps) {
  const { t } = useI18n()
  const copy = t.memorySource
  const source = view?.source

  return (
    <Dialog onOpenChange={value => !value && onClose()} open={Boolean(view)}>
      <DialogContent className="max-w-lg">
        <DialogHeader>
          <DialogTitle>{copy.title}</DialogTitle>
          <DialogDescription className="truncate">{view?.label}</DialogDescription>
        </DialogHeader>
        {!source ? (
          <p className="text-sm text-muted-foreground">{copy.unsupported}</p>
        ) : source.attributed ? (
          <div className="grid gap-4">
            <VersionBlock copy={copy} onClose={onClose} version={source} />
            {source.history.length ? (
              <div className="grid gap-3 border-t border-border/60 pt-3">
                <div className="text-[0.68rem] uppercase tracking-wide text-muted-foreground">{copy.earlierVersions}</div>
                {source.history.map((version, i) => (
                  <VersionBlock copy={copy} key={i} onClose={onClose} version={version} />
                ))}
              </div>
            ) : null}
            <p className="text-xs text-muted-foreground">{copy.note}</p>
          </div>
        ) : (
          <p className="text-sm text-muted-foreground">{copy.unattributed}</p>
        )}
      </DialogContent>
    </Dialog>
  )
}
