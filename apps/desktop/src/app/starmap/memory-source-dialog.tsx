import { useEffect, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import {
  ExactTranscriptUnsupportedError,
  getApiRequestConnection,
  getApiRequestProfile,
  getExactSessionTranscript,
  getLearningNode,
  type MemorySource,
  type MemorySourceOwner,
  type MemorySourceRef,
  type MemorySourceVersion
} from '@/hermes'
import { type Translations, useI18n } from '@/i18n'
import { publicTranscriptTurns, type PublicTurn } from '@/lib/chat-messages'
import { relativeTime } from '@/lib/time'

import { MemoryPhraseCorrection } from './memory-phrase-correction'

type SourceCopy = Translations['memorySource']

export interface MemorySourceView {
  /** The saved text as read with `source`: the exact version a phrase correction is made against. */
  content?: string
  label: string
  /** The Memory Graph node this was read for; re-read on every open. */
  nodeId: string
  /** The backend the detail came from. Every later read goes there, never to whatever is active. */
  owner: MemorySourceOwner
  source: MemorySource | undefined
}

interface MemorySourceDialogProps {
  onClose: () => void
  /** A phrase was corrected: the graph should re-read the memory. */
  onCorrected?: () => void
  view: MemorySourceView | null
}

type TranscriptState =
  | { error: string; status: 'error' }
  | { status: 'ready'; title: string; turns: PublicTurn[] }
  | { status: 'loading' }

const ORIGIN_COPY: Record<string, (copy: SourceCopy) => string> = {
  assistant_tool: copy => copy.savedInChat,
  background_review: copy => copy.savedByReview,
  journey_edit: copy => copy.editedInJourney
}

const UNAVAILABLE_COPY: Record<NonNullable<MemorySourceRef['reason']>, (copy: SourceCopy) => string> = {
  deleted: copy => copy.unavailableDeleted,
  missing: copy => copy.unavailableMissing,
  no_access: copy => copy.unavailableNoAccess,
  remote: copy => copy.unavailableRemote,
  unreadable: copy => copy.unavailableUnreadable
}

/** The backend a Memory Graph request goes to right now. */
export function currentMemorySourceOwner(): MemorySourceOwner {
  return { connectionId: getApiRequestConnection() ?? null, profile: getApiRequestProfile() ?? null }
}

function sameOwner(a: MemorySourceOwner, b: MemorySourceOwner): boolean {
  return (a.connectionId ?? null) === (b.connectionId ?? null) && (a.profile ?? null) === (b.profile ?? null)
}

function originLabel(origin: string, copy: SourceCopy): string {
  return (ORIGIN_COPY[origin] ?? (c => c.unrecorded))(copy)
}

/** The chat as recorded now, from a fresh read of the same node on the same owner. */
function liveChatRef(source: MemorySource | undefined, sessionId: string): MemorySourceRef | undefined {
  if (!source?.attributed) {
    return undefined
  }

  return [source, ...source.history]
    .flatMap(version => version.sources)
    .find(ref => ref.kind === 'chat' && ref.session_id === sessionId)
}

// Every grid here names its one column `minmax(0,1fr)`. An implicit `auto` track sizes to its
// content's min-content width, so a long unbreakable file name would widen each nested track past
// the dialog and push the chat row's View chat button outside it instead of truncating the name.

function SourceRow({
  copy,
  onViewChat,
  sourceRef
}: {
  copy: SourceCopy
  onViewChat: (ref: MemorySourceRef) => void
  sourceRef: MemorySourceRef
}) {
  const isChat = sourceRef.kind === 'chat'
  const name = isChat ? sourceRef.title || copy.untitledChat : sourceRef.path

  return (
    <li className="flex items-center gap-3 rounded-md border border-border/60 px-3 py-2">
      <div className="min-w-0 flex-1">
        <div className="text-[0.68rem] uppercase tracking-wide text-muted-foreground">
          {isChat ? copy.chat : copy.file}
        </div>
        <div className="truncate text-sm" title={name}>
          {isChat ? name : name?.split(/[\\/]/).pop()}
        </div>
        {!sourceRef.available ? (
          <div className="text-xs text-muted-foreground">
            {(UNAVAILABLE_COPY[sourceRef.reason ?? 'unreadable'] ?? UNAVAILABLE_COPY.unreadable)(copy)}
          </div>
        ) : null}
      </div>
      {/* A file path names the owner's disk, which may be another machine: shown, never opened here. */}
      {isChat ? (
        <Button
          className="shrink-0"
          disabled={!sourceRef.available}
          onClick={() => onViewChat(sourceRef)}
          size="sm"
          variant="outline"
        >
          {copy.viewChat}
        </Button>
      ) : null}
    </li>
  )
}

function VersionBlock({
  copy,
  onViewChat,
  version
}: {
  copy: SourceCopy
  onViewChat: (ref: MemorySourceRef) => void
  version: MemorySourceVersion
}) {
  const savedAt = version.saved_at ? Date.parse(version.saved_at) : NaN

  return (
    <section className="grid min-w-0 grid-cols-[minmax(0,1fr)] gap-2">
      <div className="text-sm font-medium">
        {originLabel(version.origin, copy)}
        {Number.isFinite(savedAt) ? (
          <span className="ml-2 text-xs font-normal text-muted-foreground">{relativeTime(savedAt)}</span>
        ) : null}
      </div>
      {version.sources.length ? (
        <ul className="grid min-w-0 grid-cols-[minmax(0,1fr)] gap-2">
          {version.sources.map(ref => (
            <SourceRow
              copy={copy}
              key={`${ref.kind}:${ref.session_id ?? ref.path}`}
              onViewChat={onViewChat}
              sourceRef={ref}
            />
          ))}
        </ul>
      ) : (
        <p className="text-xs text-muted-foreground">{copy.noSources}</p>
      )}
    </section>
  )
}

function TranscriptPanel({ copy, onBack, state }: { copy: SourceCopy; onBack: () => void; state: TranscriptState }) {
  return (
    <div className="grid min-w-0 grid-cols-[minmax(0,1fr)] gap-3">
      <div className="flex min-w-0 items-center justify-between gap-2">
        <div className="min-w-0 truncate text-sm font-medium">
          {state.status === 'ready' ? state.title || copy.untitledChat : copy.chat}
        </div>
        <Button className="shrink-0" onClick={onBack} size="sm" variant="ghost">
          {copy.back}
        </Button>
      </div>
      {state.status === 'loading' ? (
        <p className="text-sm text-muted-foreground">{copy.loadingChat}</p>
      ) : state.status === 'error' ? (
        <p className="text-sm text-muted-foreground">{state.error}</p>
      ) : (
        <>
          <p className="text-xs text-muted-foreground">{copy.readOnlyNote}</p>
          <ol aria-label={copy.chat} className="grid min-w-0 max-h-[50vh] grid-cols-[minmax(0,1fr)] gap-2 overflow-y-auto">
            {state.turns.map(turn => (
              <li className="rounded-md border border-border/60 px-3 py-2" key={turn.id}>
                <div className="text-[0.68rem] uppercase tracking-wide text-muted-foreground">
                  {turn.role === 'user' ? copy.roleUser : copy.roleAssistant}
                </div>
                <div className="whitespace-pre-wrap text-sm [overflow-wrap:anywhere]">{turn.text}</div>
              </li>
            ))}
          </ol>
        </>
      )}
    </div>
  )
}

/** "Where this came from": the chat and files a memory was saved from, as checked now. The
 *  chat opens read-only, here, as that exact chat: never resumed, never its continuation. */
export function MemorySourceDialog({ onClose, onCorrected, view: opened }: MemorySourceDialogProps) {
  const { t } = useI18n()
  const copy = t.memorySource
  // After a correction the memory has a new id, text and source; the dialog follows it.
  const [corrected, setCorrected] = useState<MemorySourceView | null>(null)
  const view = corrected ?? opened
  const source = view?.source
  const [transcript, setTranscript] = useState<TranscriptState | null>(null)
  // Any newer open, Back, close or owner switch strands an in-flight transcript read.
  const request = useRef(0)

  // A new view, or none (the parent closes it on a profile switch), strands any read in flight.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- request token bump, not an atom mirror
  useEffect(() => {
    request.current += 1
    setTranscript(null)
    setCorrected(null)
  }, [opened])

  const afterCorrection = async (next: { content: string; nodeId: string }) => {
    if (!view) {
      return
    }

    // The heading names the memory as it reads now, the way the graph labels it.
    const base = { ...view, content: next.content, label: next.content.split('\n')[0].slice(0, 80), nodeId: next.nodeId }
    setCorrected(base)
    onCorrected?.()

    try {
      // Re-read where the corrected memory came from: the edit is recorded, earlier versions kept.
      const fresh = await getLearningNode(next.nodeId, view.owner)

      if (sameOwner(view.owner, currentMemorySourceOwner())) {
        setCorrected({ ...base, content: fresh.content, source: fresh.source })
      }
    } catch {
      // The correction landed; a failed re-read leaves the earlier source list on screen.
    }
  }

  const correction =
    view?.content !== undefined ? (
      <MemoryPhraseCorrection
        content={view.content}
        nodeId={view.nodeId}
        onCorrected={next => void afterCorrection(next)}
        onOwnerMoved={onClose}
        owner={view.owner}
        ownerCurrent={() => sameOwner(view.owner, currentMemorySourceOwner())}
      />
    ) : null

  const viewChat = async (ref: MemorySourceRef) => {
    const sessionId = ref.session_id

    if (!view || !sessionId) {
      return
    }

    const token = ++request.current
    // The detail belongs to the backend it was read from. Once the window talks to another one
    // (profile or connection), nothing here is that backend's anymore: close, never show it.
    const moved = () => !sameOwner(view.owner, currentMemorySourceOwner())

    const stale = () => {
      if (token === request.current && moved()) {
        request.current += 1
        onClose()
      }

      return token !== request.current
    }

    if (stale()) {
      return
    }

    setTranscript({ status: 'loading' })

    try {
      // Re-check on click: the chat may be deleted or the memory re-saved since the list was read.
      const fresh = liveChatRef((await getLearningNode(view.nodeId, view.owner)).source, sessionId)

      if (stale()) {
        return
      }

      if (!fresh?.available) {
        setTranscript({ error: copy.chatGone, status: 'error' })

        return
      }

      const messages = await getExactSessionTranscript(sessionId, view.owner)

      if (!stale()) {
        setTranscript({ status: 'ready', title: fresh.title ?? '', turns: publicTranscriptTurns(messages) })
      }
    } catch (err) {
      if (!stale()) {
        setTranscript({
          error: err instanceof ExactTranscriptUnsupportedError ? copy.exactUnsupported : copy.loadFailed,
          status: 'error'
        })
      }
    }
  }

  const back = () => {
    request.current += 1
    setTranscript(null)
  }

  return (
    <Dialog onOpenChange={value => !value && onClose()} open={Boolean(view)}>
      <DialogContent className="max-h-[90vh] max-w-lg grid-cols-1 overflow-y-auto">
        <DialogHeader>
          <DialogTitle>{copy.title}</DialogTitle>
          <DialogDescription className="truncate">{view?.label}</DialogDescription>
        </DialogHeader>
        {transcript ? (
          <TranscriptPanel copy={copy} onBack={back} state={transcript} />
        ) : (
          // One stable parent for the correction: a save changes the source branch above it
          // (unrecorded -> edited by you), and a remount there would drop its saved notice.
          <div className="grid min-w-0 grid-cols-[minmax(0,1fr)] gap-4">
            {!source ? (
              <p className="text-sm text-muted-foreground">{copy.unsupported}</p>
            ) : source.attributed ? (
              <div className="grid min-w-0 grid-cols-[minmax(0,1fr)] gap-4">
                <VersionBlock copy={copy} onViewChat={ref => void viewChat(ref)} version={source} />
                {source.history.length ? (
                  <div className="grid min-w-0 grid-cols-[minmax(0,1fr)] gap-3 border-t border-border/60 pt-3">
                    <div className="text-[0.68rem] uppercase tracking-wide text-muted-foreground">
                      {copy.earlierVersions}
                    </div>
                    {source.history.map((version, i) => (
                      <VersionBlock copy={copy} key={i} onViewChat={ref => void viewChat(ref)} version={version} />
                    ))}
                  </div>
                ) : null}
                <p className="text-xs text-muted-foreground">{copy.note}</p>
              </div>
            ) : (
              <p className="text-sm text-muted-foreground">{copy.unattributed}</p>
            )}
            {correction}
          </div>
        )}
      </DialogContent>
    </Dialog>
  )
}
