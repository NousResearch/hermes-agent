import { type SyntheticEvent, useEffect, useMemo, useRef, useState } from 'react'

import {
  MarkdownPreview,
  pdfDataUrlToBlob,
  PreviewSelectAllScroller,
  SourceView
} from '@/app/chat/right-rail/preview-file'
import { Button } from '@/components/ui/button'
import { PreviewDocumentFrame } from '@/components/ui/preview-document-frame'
import { Skeleton } from '@/components/ui/skeleton'
import type { HermesReadFileErrorResult, HermesReadFileTextResult } from '@/global'
import { resolveAgentHostPath } from '@/lib/agent-path'
import {
  DesktopFileMissingError,
  type DesktopFsSessionScope,
  isReadFileErrorResult,
  readDesktopFileDataUrl,
  readDesktopFileText
} from '@/lib/desktop-fs'
import { type FileOrigin, userDevicePath } from '@/lib/local-file'
import { composeRemotePreview } from '@/lib/local-preview'
import { shikiLanguageForFilename } from '@/lib/markdown-code'
import { filePathFromMediaPath, mediaStreamUrl, resolveMediaPlaybackSrc } from '@/lib/media'

import type { ArtifactRecord } from '../artifacts/artifact-utils'
import type { IndexedChat } from '../artifacts/item-index-snapshot'

import { itemOrigin, itemOwner } from './library-actions'
import { useLibraryCopy } from './library-copy'
import { parseDelimited } from './library-delimited'
import type { FilePreviewKind } from './library-file-kind'
import { useLibraryPreviewCopy } from './library-preview-copy'
import { useItemRestores } from './library-versions'

const TABLE_ROWS = 500

export type FileViewMode = 'rendered' | 'source'

export interface FileBodyProps {
  item: ArtifactRecord
  chat: IndexedChat | undefined
  kind: FilePreviewKind
  mode: FileViewMode
  onOpenExternal: (item: ArtifactRecord) => void
}

interface FileRead<T> {
  error: null | string
  value: null | T
}

interface FileReader<T> {
  /** This computer's disk, whichever machine the window or the chat is on. */
  disk: (path: string) => Promise<T>
  /** The machine and profile that own the chat. */
  owner: (path: string, scope: DesktopFsSessionScope) => Promise<T>
}

async function fromDisk<T>(read: Promise<HermesReadFileErrorResult | T>): Promise<T> {
  const result = await read

  if (isReadFileErrorResult(result)) {
    throw new DesktopFileMissingError(result)
  }

  return result
}

/** The item's origin, the same object until what it says changes: an index refresh rebuilds items and
 *  chats, and must not read an open file again. */
function useItemOrigin({ chat, item }: Pick<FileBodyProps, 'chat' | 'item'>): FileOrigin {
  const { connectionId, onUserDevice, sessionId } = itemOrigin(item, chat)

  return useMemo(() => ({ connectionId, onUserDevice, sessionId }), [connectionId, onUserDevice, sessionId])
}

/** Where this computer has the item's file when an agent on another machine made it here, else null. */
const pathHere = async (path: string, origin: FileOrigin) => (origin.onUserDevice ? userDevicePath(path, origin) : null)

/** An agent in Docker names a path only its sandbox has; this computer reads it at its host path. */
async function readItemFile<T>(path: string, scope: DesktopFsSessionScope, read: FileReader<T>['owner']): Promise<T> {
  try {
    return await read(path, scope)
  } catch (error) {
    const hostPath = error instanceof DesktopFileMissingError ? await resolveAgentHostPath(path, scope) : null

    if (!hostPath) {
      throw error
    }

    return read(hostPath, scope)
  }
}

/** One read of the item's file: from this computer when the chat's agent, on another machine, made it
 *  here, else on the machine and profile that own the chat. `reader` must be stable. */
function useItemFile<T>({ chat, item }: Pick<FileBodyProps, 'chat' | 'item'>, reader: FileReader<T>) {
  const [state, setState] = useState<FileRead<T>>({ error: null, value: null })
  const [attempt, setAttempt] = useState(0)
  const origin = useItemOrigin({ chat, item })
  // A restore rewrites the file: read it again rather than show the version it replaced.
  const restores = useItemRestores(item, chat)
  const connectionId = itemOwner(chat)?.connectionId
  const profile = chat?.profile ?? item.profile

  useEffect(() => {
    let live = true
    const path = filePathFromMediaPath(item.value)
    const owner = connectionId || profile ? { connectionId, profile } : undefined

    setState({ error: null, value: null })
    pathHere(path, origin)
      .then(here => (here ? reader.disk(here) : readItemFile(path, { owner, sessionId: item.sessionId }, reader.owner)))
      .then(
        value => live && setState({ error: null, value }),
        error => live && setState({ error: error instanceof Error ? error.message : String(error), value: null })
      )

    return () => {
      live = false
    }
  }, [attempt, connectionId, item.sessionId, item.value, origin, profile, reader, restores])

  return { ...state, retry: () => setAttempt(count => count + 1) }
}

const readText: FileReader<HermesReadFileTextResult> = {
  disk: path => fromDisk(window.hermesDesktop.readFileText(path)),
  owner: (path, scope) => readDesktopFileText(path, scope)
}

/** The whole document, not its first part: half a page renders as a broken one. */
const readHtml: FileReader<HermesReadFileTextResult> = {
  disk: path => fromDisk(window.hermesDesktop.readFileText(path, { full: true })),
  owner: (path, scope) => readDesktopFileText(path, scope, true)
}

const readPdf: FileReader<Blob> = {
  disk: async path => pdfDataUrlToBlob(await fromDisk(window.hermesDesktop.readFileDataUrl(path))),
  owner: async (path, scope) => pdfDataUrlToBlob(await readDesktopFileDataUrl(path, scope))
}

function LoadingBody() {
  return (
    <div className="library-markdown-stage">
      <div aria-busy="true" className="library-markdown-skeleton" role="status">
        <Skeleton className="h-5 w-2/5" />
        <Skeleton className="h-3 w-full" />
        <Skeleton className="h-3 w-5/6" />
        <Skeleton className="h-3 w-3/4" />
      </div>
    </div>
  )
}

interface FailedBodyProps extends Pick<FileBodyProps, 'item' | 'onOpenExternal'> {
  message: string
  onRetry?: () => void
}

function FailedBody({ item, message, onOpenExternal, onRetry }: FailedBodyProps) {
  const { retry } = useLibraryCopy()
  const copy = useLibraryPreviewCopy()

  return (
    <div className="library-markdown-stage">
      <div className="library-markdown-error" role="alert">
        <p>{message}</p>
        <div className="flex items-center gap-2">
          {onRetry && (
            <Button onClick={onRetry} size="sm" variant="secondary">
              {retry}
            </Button>
          )}
          <Button onClick={() => onOpenExternal(item)} size="sm" variant={onRetry ? 'ghost' : 'secondary'}>
            {copy.openFile}
          </Button>
        </div>
      </div>
    </div>
  )
}

function TableBody({ separator, text }: { separator: string; text: string }) {
  const copy = useLibraryPreviewCopy()
  const { more, rows } = useMemo(() => parseDelimited(text, separator, TABLE_ROWS + 1), [separator, text])
  const [head = [], ...body] = rows
  const columns = useMemo(() => rows.reduce((most, row) => Math.max(most, row.length), 0), [rows])
  const cells = Array.from({ length: columns }, (_, column) => column)

  return (
    <PreviewSelectAllScroller className="library-data-stage">
      <table className="library-data-table" data-selectable-text="true" dir="auto">
        <thead>
          <tr>
            {cells.map(column => (
              <th key={column} scope="col">
                {head[column]}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {body.map((row, index) => (
            <tr key={index}>
              {cells.map(column => (
                <td key={column}>{row[column]}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      {more && <p className="library-file-note">{copy.rowsShown(body.length)}</p>}
    </PreviewSelectAllScroller>
  )
}

function HtmlBody({ label, text }: { label: string; text: string }) {
  // The same isolation as the chat's HTML preview: no network, no app origin, scripts only when it has some.
  const preview = useMemo(() => composeRemotePreview(text), [text])

  return (
    <PreviewDocumentFrame
      className="library-file-frame"
      key={preview?.scripts ? 'interactive' : 'static'}
      referrerPolicy="no-referrer"
      sandbox={preview?.scripts ? 'allow-scripts' : ''}
      srcDoc={preview?.document ?? ''}
      title={label}
    />
  )
}

function TextContent({ item, kind, mode, text }: Omit<FileBodyProps, 'chat' | 'onOpenExternal'> & { text: string }) {
  if (mode === 'rendered' && kind === 'markdown') {
    return (
      // The stage owns ⌘A: its padding and min-height sit outside the content, so a click there must
      // still scope select-all.
      <PreviewSelectAllScroller className="library-markdown-stage">
        <div className="library-markdown-body">
          <MarkdownPreview filePath={item.value} text={text} />
        </div>
      </PreviewSelectAllScroller>
    )
  }

  if (mode === 'rendered' && kind === 'html') {
    return <HtmlBody label={item.label} text={text} />
  }

  if (mode === 'rendered' && kind === 'table') {
    return <TableBody separator={/\.tsv$/i.test(item.value) ? '\t' : ','} text={text} />
  }

  return (
    <div className="library-source-stage">
      <SourceView language={shikiLanguageForFilename(item.value) || 'text'} text={text} />
    </div>
  )
}

function TextBody({ chat, item, kind, mode, onOpenExternal }: FileBodyProps) {
  const copy = useLibraryPreviewCopy()
  const { error, retry, value } = useItemFile({ chat, item }, kind === 'html' ? readHtml : readText)

  if (error !== null) {
    return <FailedBody item={item} message={error} onOpenExternal={onOpenExternal} onRetry={retry} />
  }

  if (!value) {
    return <LoadingBody />
  }

  if (value.binary) {
    return <FailedBody item={item} message={copy.noPreview} onOpenExternal={onOpenExternal} />
  }

  return (
    <>
      {value.truncated && <p className="library-file-note">{copy.truncated}</p>}
      <TextContent
        item={item}
        kind={kind}
        // A page cut off in the middle would render wrong; its text is still right.
        mode={kind === 'html' && value.truncated ? 'source' : mode}
        text={value.text ?? ''}
      />
    </>
  )
}

function PdfBody({ chat, item, onOpenExternal }: FileBodyProps) {
  const { error, retry, value } = useItemFile({ chat, item }, readPdf)
  const [url, setUrl] = useState('')

  // Chromium's PDF viewer stays blank for a large data: URL.
  useEffect(() => {
    if (!value) {
      return
    }

    const objectUrl = URL.createObjectURL(value)
    setUrl(objectUrl)

    return () => {
      setUrl('')
      URL.revokeObjectURL(objectUrl)
    }
  }, [value])

  if (error !== null) {
    return <FailedBody item={item} message={error} onOpenExternal={onOpenExternal} onRetry={retry} />
  }

  return url ? <iframe className="library-file-frame" src={url} title={item.label} /> : <LoadingBody />
}

/** Audio and video from a seekable stream. The Webapp's stream address expires, so a clip that did
 *  play gets a fresh one when it stops loading and goes on from where it was. */
function MediaBody({ chat, item, kind, onOpenExternal }: FileBodyProps) {
  const copy = useLibraryPreviewCopy()
  const [media, setMedia] = useState({ failed: false, src: '' })
  const [attempt, setAttempt] = useState(0)
  const loaded = useRef(false)
  const resumeAt = useRef(0)
  const origin = useItemOrigin({ chat, item })
  const connectionId = itemOwner(chat)?.connectionId
  const profile = chat?.profile ?? item.profile

  useEffect(() => {
    let live = true

    pathHere(item.value, origin)
      .then(here =>
        here
          ? mediaStreamUrl(here)
          : resolveMediaPlaybackSrc(item.value, { connectionId, profile }, item.sessionId, true)
      )
      .then(
        src => live && setMedia({ failed: !src, src }),
        () => live && setMedia({ failed: true, src: '' })
      )

    return () => {
      live = false
    }
  }, [attempt, connectionId, item.sessionId, item.value, origin, profile])

  if (media.failed) {
    return <FailedBody item={item} message={copy.cannotPlay} onOpenExternal={onOpenExternal} />
  }

  if (!media.src) {
    return <LoadingBody />
  }

  const player = {
    'aria-label': item.label,
    controls: true,
    onError: (event: SyntheticEvent<HTMLMediaElement>) => {
      if (loaded.current) {
        loaded.current = false
        resumeAt.current = event.currentTarget.currentTime
        setAttempt(count => count + 1)
      } else {
        setMedia({ failed: true, src: '' })
      }
    },
    onLoadedMetadata: (event: SyntheticEvent<HTMLMediaElement>) => {
      loaded.current = true

      if (resumeAt.current > 0) {
        event.currentTarget.currentTime = resumeAt.current
      }
    },
    preload: 'metadata',
    src: media.src
  }

  return <div className="library-media-stage">{kind === 'video' ? <video {...player} /> : <audio {...player} />}</div>
}

/** The file itself on the preview's stage, read only: the chat pane's renderers over the Library's
 *  own reads, which follow the item's chat even when no open chat list knows it. */
export function FileBody(props: FileBodyProps) {
  if (props.kind === 'pdf') {
    return <PdfBody {...props} />
  }

  return props.kind === 'audio' || props.kind === 'video' ? <MediaBody {...props} /> : <TextBody {...props} />
}
