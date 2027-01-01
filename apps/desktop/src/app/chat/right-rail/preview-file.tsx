import { fileUrlToNativePath } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import type * as React from 'react'
import type {
  ComponentProps,
  CSSProperties,
  DragEvent as ReactDragEvent,
  MouseEvent as ReactMouseEvent,
  ReactNode
} from 'react'
import { createContext, Fragment, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react'
import { flushSync } from 'react-dom'
import { defaultRehypePlugins, defaultRemarkPlugins, Streamdown } from 'streamdown'

import { HERMES_PATHS_MIME } from '@/app/chat/hooks/use-composer-actions'
import { RichCodeBlock } from '@/components/assistant-ui/embeds'
import { CodeEditor } from '@/components/chat/code-editor'
import { FileDiffPanel } from '@/components/chat/diff-lines'
import { FileHistoryButton } from '@/components/chat/file-history-button'
import { chunkTextLines, useFixedRowWindow } from '@/components/chat/fixed-row-window'
import { SOURCE_VIEW_THEME as SHIKI_THEME } from '@/components/chat/shiki-config'
import { LazyShiki as ShikiHighlighter, ViewportShiki } from '@/components/chat/shiki-highlighter'
import { ShowInFolderFrom } from '@/components/chat/show-in-folder'
import { PageLoader } from '@/components/page-loader'
import { $shownOverlayPane } from '@/components/pane-shell/narrow-overlay-state'
import { usePaneGroup } from '@/components/pane-shell/pane-visibility'
import { findGroup } from '@/components/pane-shell/tree/model'
import { $layoutTree } from '@/components/pane-shell/tree/store'
import { Tip, TipHintLabel, TipKeybindLabel } from '@/components/ui/tooltip'
import { translateNow, useI18n } from '@/i18n'
import {
  desktopFileDiff,
  DesktopFileMissingError,
  desktopFsCacheKey,
  desktopFsGatewayApi,
  desktopFsRequestRouteKey,
  desktopFsSessionOwner,
  desktopGitRoot,
  isDesktopFsRemoteMode,
  isReadFileErrorResult,
  readDesktopFileDataUrl,
  readDesktopFileText,
  type TextFileSource,
  writeDesktopFileText
} from '@/lib/desktop-fs'
import { ExternalLink } from '@/lib/external-link'
import { parseFrontmatter } from '@/lib/frontmatter'
import { Check, Pencil, X } from '@/lib/icons'
import { createMemoizedMathPlugin } from '@/lib/katex-memo'
import { formatCombo } from '@/lib/keybinds/combo'
import { normalizeOrLocalPreviewTarget } from '@/lib/local-preview'
import { shikiLanguageForFilename, wrapsLongLines } from '@/lib/markdown-code'
import { normalizeFilePreviewMath } from '@/lib/markdown-preprocess'
import {
  decodeHashFragment,
  isPreviewFileHref,
  noteDirectory,
  rehypePreviewHeadingIds,
  rehypePreviewSourceLines,
  remarkPreviewFileLinks,
  scrollPreviewHeading
} from '@/lib/preview-markdown-links'
import { previewTargetFromMarkdownHref } from '@/lib/preview-targets'
import { chatRunsElsewhere } from '@/lib/profile-override'
import { cn } from '@/lib/utils'
import { getFileRenameSeq, wasFilePathRenamedSince, withFileSaveLock } from '@/store/file-actions'
import { openFileHistory } from '@/store/file-history'
import { $rightRailActiveTabId } from '@/store/layout'
import {
  isPreviewTargetRetargeted,
  isRenamedPreviewTarget,
  markPreviewTabMissing,
  openPreview,
  type PreviewTarget
} from '@/store/preview'
import { previewDraft, resumablePreviewEditor, setPreviewDraft } from '@/store/preview-edit'
import { PREVIEW_TILE_PREFIX } from '@/store/preview-explicit'
import { previewFileMachine } from '@/store/preview-ownership'
import { $connection } from '@/store/session'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { $portalShell } from '@/store/shell-variant'
import { notifyWorkspaceChanged } from '@/store/workspace-events'

import { EditorSelectionToChat } from './editor-selection-to-chat'
import { DiskConflictNotice, type DiskText, fileEditScopeKey, lostBytes, useDiskConflict } from './preview-disk-conflict'
import { usePreviewEditShortcut } from './preview-edit-shortcut'
import { previewFileIsWatched, resolveBinaryPreviewDataUrl } from './preview-file-watch'
import { useLeaveEdit } from './preview-leave-edit'
import { type LineSelection, useLineSelection } from './preview-line-selection'
import { MarkdownSpan } from './preview-math'
import { type SaveRequest, useQueuedSave } from './preview-queued-save'
import { EditorPlaceBox, editorStart, readingPlace, type ReadingPlace, RestoreReadingPlace } from './preview-reading-place'
import { usePreviewSelectAll } from './preview-select-all'
import { type SourceBodyProps, WrappedSource } from './preview-wrapped-source'
import { ReportExportMenu } from './report-export-menu'

const TEXT_PREVIEW_MAX_BYTES = 8 * 1024 * 1024
const SOURCE_CHUNK_LINES = 200
const SOURCE_LINE_PX = 20
const SOURCE_OVERSCAN_LINES = 400

// Math plugin for the static file preview, configured once at module scope.
// Mirrors the chat transcript's plugin (`markdown-text.tsx`) — same memoized
// KaTeX wrapper, with `singleDollarTextMath: true` so `$x$` renders inline.
const previewMathPlugin = createMemoizedMathPlugin({ singleDollarTextMath: true })

type EmptyStateTone = 'neutral' | 'warning'

const TONE_STYLES: Record<EmptyStateTone, { cube: string; primary: string }> = {
  neutral: {
    cube: 'text-muted-foreground/35',
    primary: 'border-border bg-background text-foreground hover:bg-accent'
  },
  warning: {
    cube: 'text-ds-warning/70',
    primary:
      'border-ds-warning/40 bg-ds-warning/10 text-ds-warning hover:bg-ds-warning/15'
  }
}

function PreviewCubeIcon({ className }: { className?: string }) {
  return (
    <svg aria-hidden="true" className={cn('size-16', className)} viewBox="0 0 64 64">
      <path
        d="M32 5 56 18.5v27L32 59 8 45.5v-27L32 5Z"
        fill="none"
        stroke="currentColor"
        strokeLinejoin="round"
        strokeWidth="1.25"
      />
      <path
        d="M8 18.5 32 32l24-13.5M32 32v27"
        fill="none"
        stroke="currentColor"
        strokeLinejoin="round"
        strokeWidth="1.25"
      />
      <path d="M20 11.75 44 25.25" fill="none" opacity="0.45" stroke="currentColor" strokeWidth="0.9" />
    </svg>
  )
}

interface PreviewEmptyStateProps {
  body?: ReactNode
  consoleHeight?: number
  primaryAction?: { disabled?: boolean; label: string; onClick: () => void }
  secondaryAction?: { disabled?: boolean; label: string; onClick: () => void }
  title: string
  tone?: EmptyStateTone
}

export function PreviewEmptyState({
  body,
  consoleHeight = 0,
  primaryAction,
  secondaryAction,
  title,
  tone = 'neutral'
}: PreviewEmptyStateProps) {
  const styles = TONE_STYLES[tone]

  return (
    <div
      className="absolute inset-x-0 top-0 z-10 grid place-items-center bg-background px-8 py-10 text-center bottom-(--preview-error-bottom)"
      style={{ '--preview-error-bottom': `${consoleHeight}px` } as CSSProperties}
    >
      <div className="grid max-w-sm justify-items-center gap-5">
        <PreviewCubeIcon className={styles.cube} />
        <div className="grid gap-2">
          <div className="text-sm font-medium text-foreground">{title}</div>
          {body && <div className="text-xs leading-relaxed text-muted-foreground">{body}</div>}
        </div>
        {(primaryAction || secondaryAction) && (
          <div className="grid justify-items-center gap-2">
            {primaryAction && (
              <button
                className={cn(
                  'rounded-full border px-3.5 py-1.5 text-xs font-medium shadow-xs transition-colors disabled:cursor-default disabled:opacity-60',
                  styles.primary
                )}
                disabled={primaryAction.disabled}
                onClick={primaryAction.onClick}
                type="button"
              >
                {primaryAction.label}
              </button>
            )}
            {secondaryAction && (
              <button
                className="text-[0.6875rem] font-medium text-muted-foreground underline decoration-current/20 underline-offset-4 transition-colors hover:text-foreground disabled:cursor-default disabled:text-muted-foreground/55 disabled:no-underline"
                disabled={secondaryAction.disabled}
                onClick={secondaryAction.onClick}
                type="button"
              >
                {secondaryAction.label}
              </button>
            )}
          </div>
        )}
      </div>
    </div>
  )
}

interface LocalPreviewState {
  binary?: boolean
  byteSize?: number
  dataUrl?: string
  /** Working-tree-vs-HEAD unified diff, when the file has uncommitted changes. */
  diff?: string
  error?: string
  language?: string
  /** The read confirmed the file is gone (not a transient failure) — renders
   *  the explicit tombstone and prunes the tab from future restores. */
  missing?: boolean
  text?: string
  /** The read `text` came from; a save needs it to keep the file's line endings. */
  source?: TextFileSource
  textKey?: string
  loading: boolean
  /** Some bytes are not UTF-8: they were read as U+FFFD, and writing `text` back would destroy them. */
  lossy?: boolean
  truncated?: boolean
}

function filePathForTarget(target: PreviewTarget) {
  if (target.path) {
    return target.path
  }

  return fileUrlToNativePath(target.url) ?? target.url
}

function formatBytes(bytes: number | undefined) {
  if (!bytes) {
    return translateNow('preview.unknownSize')
  }

  const units = ['B', 'KB', 'MB', 'GB']
  let value = bytes
  let unit = 0

  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024
    unit += 1
  }

  return `${value >= 10 || unit === 0 ? value.toFixed(0) : value.toFixed(1)} ${units[unit]}`
}

function looksBinaryBytes(bytes: Uint8Array) {
  if (!bytes.length) {
    return false
  }

  let suspicious = 0

  for (const byte of bytes.slice(0, 4096)) {
    if (byte === 0) {
      return true
    }

    if (byte < 32 && byte !== 9 && byte !== 10 && byte !== 13) {
      suspicious += 1
    }
  }

  return suspicious / Math.min(bytes.length, 4096) > 0.12
}

export function pdfDataUrlToBlob(dataUrl: string) {
  const comma = dataUrl.indexOf(',')

  if (comma < 0 || !dataUrl.startsWith('data:')) {
    throw new Error('Invalid PDF data URL')
  }

  const metadata = dataUrl
    .slice(5, comma)
    .split(';')
    .map(part => part.trim().toLowerCase())

  const payload = dataUrl.slice(comma + 1)

  if (metadata[0] !== 'application/pdf' || !metadata.slice(1).includes('base64')) {
    throw new Error('Invalid PDF data URL type')
  }

  let binary: string

  try {
    binary = atob(decodeURIComponent(payload))
  } catch {
    throw new Error('Invalid PDF data URL payload')
  }

  if (!binary.startsWith('%PDF-')) {
    throw new Error('Invalid PDF file header')
  }

  const bytes = new Uint8Array(binary.length)

  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index)
  }

  return new Blob([bytes], { type: 'application/pdf' })
}

async function readTextPreview(filePath: string, sessionId?: string, full?: boolean) {
  try {
    return await readDesktopFileText(filePath, { sessionId }, full ? { full: true } : undefined)
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)

    if (!message.includes("No handler registered for 'hermes:readFileText'")) {
      throw error
    }
  }

  // Back-compat for a running Electron process whose preload hasn't been
  // restarted since readFileText was added. readFileDataUrl already existed.
  const dataUrl = await window.hermesDesktop.readFileDataUrl(filePath)

  if (isReadFileErrorResult(dataUrl)) {
    throw new Error(dataUrl.message || `File read failed: ${dataUrl.error}`)
  }

  const [, metadata = '', data = ''] = dataUrl.match(/^data:([^,]*),(.*)$/) || []
  const base64 = metadata.includes(';base64')
  const mimeType = metadata.replace(/;base64$/, '') || undefined
  const raw = base64 ? atob(data) : decodeURIComponent(data)
  const bytes = Uint8Array.from(raw, ch => ch.charCodeAt(0))

  return {
    binary: looksBinaryBytes(bytes),
    byteSize: bytes.byteLength,
    mimeType,
    path: filePath,
    text: new TextDecoder().decode(bytes)
  }
}

// Lightweight markdown renderer for file previews. Streamdown does the parse;
// our components keep typography simple and route fenced code through the highlighter
// without the library's copy/download/fullscreen chrome.
const MD_TAG_CLASSES = {
  h1: 'mb-3 mt-6 text-3xl font-bold leading-tight tracking-tight first:mt-0',
  h2: 'mb-2.5 mt-5 text-2xl font-semibold leading-snug tracking-tight first:mt-0',
  h3: 'mb-2 mt-4 text-xl font-semibold leading-snug first:mt-0',
  h4: 'mb-2 mt-3 text-base font-semibold leading-snug first:mt-0',
  p: 'mb-4 leading-relaxed text-foreground last:mb-0',
  ul: 'mb-4 list-disc pl-6 marker:text-muted-foreground/70 last:mb-0',
  ol: 'mb-4 list-decimal pl-6 marker:text-muted-foreground/70 last:mb-0',
  li: 'mt-1 leading-relaxed',
  blockquote: 'mb-4 border-l-2 border-border pl-3 text-muted-foreground italic last:mb-0',
  pre: 'mb-4 overflow-hidden rounded-lg border border-border bg-card font-mono text-xs leading-relaxed last:mb-0 [&_pre]:m-0 [&_pre]:overflow-x-auto [&_pre]:bg-transparent! [&_pre]:p-3 [&_pre]:font-mono',
  hr: 'my-6 border-border',
  th: 'px-3 py-2 text-left text-sm font-semibold text-foreground',
  td: 'px-3 py-2 align-top text-sm leading-relaxed',
  thead: 'bg-muted/35 text-muted-foreground'
} as const

function tagged<T extends keyof typeof MD_TAG_CLASSES>(Tag: T) {
  const base = MD_TAG_CLASSES[Tag]

  const Component = (({ className, ...rest }: ComponentProps<T>) => {
    const Element = Tag as React.ElementType

    return <Element className={cn(base, className)} {...rest} />
  }) as React.FC<ComponentProps<T>>

  Component.displayName = `Md.${Tag}`

  return Component
}

function MarkdownCode({ className, children, ...props }: ComponentProps<'code'>) {
  const language = /language-([^\s]+)/.exec(className || '')?.[1]

  if (!language) {
    return (
      <code
        className={cn(
          'rounded bg-muted px-1 py-0.5 font-mono text-[0.86em] text-pink-700 dark:text-pink-300',
          className
        )}
        {...props}
      >
        {children}
      </code>
    )
  }

  const code = String(children).replace(/\n$/, '')

  // Off-screen fences stay plain text: one element per token for a whole file slows typing in the chat.
  const highlighted = <ViewportShiki code={code} language={language} theme={SHIKI_THEME} />

  // ```mermaid / ```svg fences route to the shared lazy renderers (same
  // registry the chat transcript uses); everything else stays on the highlighter.
  return <RichCodeBlock code={code} fallback={highlighted} language={language} />
}

function MarkdownTable({ className, ...rest }: ComponentProps<'table'>) {
  return (
    <div className="mb-4 w-full overflow-x-auto rounded-lg border border-border last:mb-0">
      <table
        className={cn(
          'm-0 w-full min-w-[18rem] border-collapse [&_tr]:border-b [&_tr]:border-border last:[&_tr]:border-0',
          className
        )}
        {...rest}
      />
    </div>
  )
}

function MarkdownImage({ alt, src, ...rest }: ComponentProps<'img'>) {
  return (
    <img
      alt={alt ?? ''}
      className="my-3 max-h-96 w-auto max-w-full rounded-lg border border-border object-contain shadow-sm"
      src={src}
      {...rest}
    />
  )
}

const PreviewNoteContext = createContext<{ filePath?: string; sessionId?: string }>({})

const MARKDOWN_LINK_CLASS = 'text-foreground underline underline-offset-2 hover:text-primary'

// Each open supplies a fresh target, even when it reuses a tab. Keep the jump
// off the file URL and out of persisted tabs, and consume it once after load.
const pendingHeadings = new WeakMap<PreviewTarget, string>()

async function resolveLiteralNoteLink(target: string, cwd?: string, sessionId?: string) {
  const scope = { sessionId }
  const remote = isDesktopFsRemoteMode(scope) || (await chatRunsElsewhere(scope))

  if (!remote && typeof window.hermesDesktop?.normalizePreviewTarget !== 'function') {
    return null
  }

  const literal = await normalizeOrLocalPreviewTarget(target, cwd, scope)

  // Remote classification alone doesn't confirm a file exists. Text reads supply
  // a size and HTML supplies a data URL, but images and PDFs defer their read.
  if (!literal || !remote || literal.byteSize !== undefined || literal.dataUrl) {
    return literal
  }

  if (literal.previewKind !== 'image' && literal.previewKind !== 'pdf') {
    return null
  }

  // Supply the initial render with these bytes. The file watch can still refresh them.
  const path = literal.path || literal.source
  const dataUrl = await readDesktopFileDataUrl(path, scope).catch(() => null)

  if (dataUrl) {
    return { ...literal, dataUrl }
  }

  // Files over the gateway's data URL limit still belong in their own tab.
  const stat = await desktopFsGatewayApi<{ size: number }>('stat', path, scope).catch(() => null)

  return stat?.size !== undefined ? literal : null
}

// Only the latest link may select a tab. Observe changes while resolving it:
// comparing the final tab id would miss a switch away and back.
let noteNavigation = 0

function advanceNoteNavigation() {
  return ++noteNavigation
}

async function openLinkedNote(target: string, groupId: string, filePath?: string, sessionId?: string) {
  const cwd = noteDirectory(filePath)
  const heading = isPreviewFileHref(target) ? /^(.+\.md)#(.+)$/i.exec(target) : null
  const request = advanceNoteNavigation()

  // Classic mirrors the focused split into the rail even on pointerdown,
  // before the user picks a tab. Only the source group's selection owns
  // this lookup. The single tool panel and standalone previews use the rail.
  const tree = $layoutTree.get()
  const sourcePane = tree && findGroup(tree, groupId)?.active
  const origin = !$portalShell.get() && sourcePane?.startsWith(`${PREVIEW_TILE_PREFIX}:`) ? groupId : undefined
  const cancel = () => {
    if (request === noteNavigation) {
      advanceNoteNavigation()
    }
  }
  // Closing the narrow sheet or switching to a tool leaves the preview selected in the rail.
  const stopSheet = $shownOverlayPane.get()?.startsWith(`${PREVIEW_TILE_PREFIX}:`)
    ? $shownOverlayPane.listen(cancel)
    : undefined
  const stopTab = origin ? undefined : $rightRailActiveTabId.listen(cancel)
  const stopSession = $focusedStoredSessionId.listen(cancel)
  const stopPane = $layoutTree.listen(next => {
    // Minimizing keeps the active tab, but a late reveal would reopen its group.
    const source = next && findGroup(next, groupId)
    if (sourcePane && (source?.active !== sourcePane || source.minimized)) {
      cancel()
    }
  })

  try {
    // A native path may literally contain '#'. A file: URL uses it as a delimiter.
    const literal = heading && !/^file:/i.test(target) ? await resolveLiteralNoteLink(target, cwd, sessionId) : null

    if (request !== noteNavigation) {
      return
    }

    const preview = literal ?? (await normalizeOrLocalPreviewTarget(heading?.[1] ?? target, cwd, { sessionId }))

    if (!preview || request !== noteNavigation) {
      return
    }

    if (heading && !literal) {
      pendingHeadings.set(preview, heading[2])
    }

    // A pinned note can be another machine's than the chat on screen. What it links to is on the
    // note's machine too, so it opens for the note's chat, and pinned like the note to be seen here.
    const focused = $focusedStoredSessionId.get()
    const away = preview.kind === 'file' && previewFileMachine(sessionId) !== previewFileMachine(focused)

    openPreview(preview, away ? (sessionId ?? null) : focused, undefined, undefined, undefined, away, origin)
  } finally {
    stopSheet?.()
    stopTab?.()
    stopSession()
    stopPane()
  }
}

// Same doors as chat links: web → ExternalLink (in-app browser, Cmd/Ctrl for
// native; a blank window is denied by Electron), `#preview/…` → the preview
// rail, `#fragment` → scroll this note (the hash must never reach the router).
function MarkdownLink({ children, className, href, node: _node, ...rest }: ComponentProps<'a'> & { node?: unknown }) {
  const { filePath, sessionId } = useContext(PreviewNoteContext)
  const groupId = usePaneGroup()
  const raw = href?.trim() ?? ''
  const fileTarget = previewTargetFromMarkdownHref(raw)
  const linkClass = cn(MARKDOWN_LINK_CLASS, className)

  if (!raw) {
    return <span className={linkClass}>{children}</span>
  }

  if (!fileTarget && !raw.startsWith('#')) {
    return (
      <ExternalLink className={linkClass} href={raw}>
        {children}
      </ExternalLink>
    )
  }

  return (
    <a
      {...rest}
      className={linkClass}
      href={raw}
      onAuxClick={event => void event.preventDefault()}
      onClick={event => {
        event.preventDefault()
        event.stopPropagation()

        if (fileTarget) {
          void openLinkedNote(fileTarget, groupId, filePath, sessionId)

          return
        }

        const root = event.currentTarget.closest('[data-preview-markdown]')

        if (root) {
          advanceNoteNavigation()
          scrollPreviewHeading(root, decodeHashFragment(raw))
        }
      }}
    >
      {children}
    </a>
  )
}

const MARKDOWN_COMPONENTS = {
  h1: tagged('h1'),
  h2: tagged('h2'),
  h3: tagged('h3'),
  h4: tagged('h4'),
  p: tagged('p'),
  ul: tagged('ul'),
  ol: tagged('ol'),
  li: tagged('li'),
  blockquote: tagged('blockquote'),
  pre: tagged('pre'),
  code: MarkdownCode,
  hr: tagged('hr'),
  table: MarkdownTable,
  th: tagged('th'),
  td: tagged('td'),
  thead: tagged('thead'),
  img: MarkdownImage,
  a: MarkdownLink,
  span: MarkdownSpan
}

// Passing either plugin list REPLACES Streamdown's defaults, so both spread them.
const PREVIEW_REMARK_PLUGINS = [...Object.values(defaultRemarkPlugins), remarkPreviewFileLinks]
const PREVIEW_REHYPE_PLUGINS = [...Object.values(defaultRehypePlugins), rehypePreviewHeadingIds]
const PREVIEW_REHYPE_PLUGINS_WITH_LINES = [...PREVIEW_REHYPE_PLUGINS, rehypePreviewSourceLines]

// A note's leading YAML frontmatter is metadata, not prose: as markdown it
// renders as a rule, one run-on paragraph of `key: value` lines and a
// setext heading. Show it as a key/value block above the body instead.
function FrontmatterBlock({ meta }: { meta: [string, string][] }) {
  return (
    <div
      className="mb-3 grid gap-1 rounded-lg border border-(--ui-stroke-tertiary) bg-(--ui-bg-quinary) p-3"
      data-preview-frontmatter=""
    >
      {meta.map(([key, value], index) => (
        <div className="flex gap-2 text-[0.68rem] leading-4" key={`${index}:${key}`}>
          <span className="w-28 shrink-0 font-medium text-(--ui-text-tertiary)">{key}</span>
          <span className="min-w-0 whitespace-pre-wrap break-words text-(--ui-text-secondary)">{value}</span>
        </div>
      ))}
    </div>
  )
}

export function MarkdownPreview({ filePath, sessionId, text }: { filePath?: string; sessionId?: string; text: string }) {
  // The block's lines stay as blank ones, so every block below keeps its line in the file.
  const { meta, noteText } = useMemo(() => {
    const { body, meta } = parseFrontmatter(text)

    return { meta, noteText: '\n'.repeat(text.split('\n').length - body.split('\n').length) + body }
  }, [text])

  const mathText = useMemo(() => normalizeFilePreviewMath(noteText), [noteText])
  // Math put on lines of its own moves everything below it, so then no block claims a line of the file.
  const sameLines = useMemo(() => mathText.split('\n').length === text.split('\n').length, [mathText, text])

  const note = useMemo(() => ({ filePath, sessionId }), [filePath, sessionId])

  return (
    <PreviewNoteContext.Provider value={note}>
      <div
        className="preview-markdown mx-auto max-w-3xl px-4 py-3 text-sm text-foreground"
        data-link-chat={sessionId}
        data-preview-markdown=""
        data-selectable-text="true"
      >
        {meta.length > 0 && <FrontmatterBlock meta={meta} />}
        <Streamdown
          components={MARKDOWN_COMPONENTS}
          controls={false}
          mode="static"
          parseIncompleteMarkdown={false}
          plugins={{ math: previewMathPlugin }}
          rehypePlugins={sameLines ? PREVIEW_REHYPE_PLUGINS_WITH_LINES : PREVIEW_REHYPE_PLUGINS}
          remarkPlugins={PREVIEW_REMARK_PLUGINS}
        >
          {mathText}
        </Streamdown>
      </div>
    </PreviewNoteContext.Provider>
  )
}

/** A scroll container that owns ⌘A / Ctrl+A for the read-only content inside
 *  it. The container, not the centered content, holds the visible empty space,
 *  so a click in the margin around rendered Markdown still scopes select-all. */
export function PreviewSelectAllScroller({
  children,
  className,
  findScope
}: {
  children: ReactNode
  className: string
  findScope?: string
}) {
  return (
    <div className={className} data-find-scope={findScope} data-seen-root="" {...usePreviewSelectAll()}>
      {children}
    </div>
  )
}

export function PreviewModeSwitcher({
  active,
  modes,
  onSelect,
  trailing
}: {
  active: PreviewViewMode
  modes: PreviewViewMode[]
  onSelect: (mode: PreviewViewMode) => void
  trailing?: ReactNode
}) {
  const { t } = useI18n()
  const showModes = modes.length > 1

  if (!showModes && !trailing) {
    return null
  }

  const label: Record<PreviewViewMode, string> = {
    diff: t.preview.diff,
    rendered: t.preview.renderedPreview,
    source: t.preview.source
  }

  return (
    // Fixed height so the header is byte-identical between read and edit modes —
    // swapping the trailing controls must never move the body below it.
    <div className="flex h-7 shrink-0 items-center justify-end gap-3 border-b border-border/40 px-3">
      {showModes &&
        modes.map(mode => (
          <button
            className={cn(
              'text-[0.625rem] font-bold underline-offset-4 transition-colors',
              mode === active
                ? 'text-foreground underline decoration-current/30'
                : 'text-muted-foreground hover:text-foreground'
            )}
            key={mode}
            onClick={() => onSelect(mode)}
            type="button"
          >
            {label[mode]}
          </button>
        ))}
      {trailing && <div className="flex items-center gap-1.5">{trailing}</div>}
    </div>
  )
}

// Cancel / Save controls rendered as the header's trailing slot (not a bar of
// their own) so edit mode reuses the read-mode header row verbatim.
function EditControls({
  dirty,
  onCancel,
  onSave,
  saved,
  saving
}: {
  dirty: boolean
  onCancel: () => void
  onSave: () => void
  /** This edit already saved once and stayed open. */
  saved: boolean
  saving: boolean
}) {
  const { t } = useI18n()
  // With everything saved there is nothing left to cancel: the button only leaves.
  const leaveLabel = saved && !dirty ? t.common.done : t.common.cancel

  return (
    <>
      <Tip label={<TipHintLabel hint={formatCombo('escape')} text={leaveLabel} />}>
        <button
          className="flex items-center gap-1 rounded-md px-1.5 text-[0.625rem] font-bold text-muted-foreground transition-colors hover:bg-accent hover:text-foreground"
          onClick={onCancel}
          type="button"
        >
          <X className="size-3" />
          {leaveLabel}
        </button>
      </Tip>
      <Tip label={<TipHintLabel hint={formatCombo('mod+enter')} text={t.common.save} />}>
        <button
          className="flex items-center gap-1 rounded-md bg-primary px-2 py-0.5 text-[0.625rem] font-bold text-primary-foreground shadow-xs transition-opacity hover:opacity-90 disabled:opacity-50"
          disabled={!dirty || saving}
          onClick={onSave}
          type="button"
        >
          <Check className="size-3" />
          {saving ? t.common.saving : t.common.save}
        </button>
      </Tip>
    </>
  )
}

/** The read view's header row with the edit controls in it. */
function EditHeader(controls: ComponentProps<typeof EditControls>) {
  return <PreviewModeSwitcher active="source" modes={[]} onSelect={() => {}} trailing={<EditControls {...controls} />} />
}

function SaveError({ reason }: { reason: null | string }) {
  const { t } = useI18n()

  return reason ? (
    <div className="shrink-0 border-b border-destructive/40 bg-destructive/10 px-3 py-1.5 text-[0.7rem] text-destructive">
      {t.preview.saveFailed(reason)}
    </div>
  ) : null
}

function startLineDrag(event: ReactDragEvent<HTMLElement>, filePath: string, { end, start }: LineSelection) {
  const lineEnd = end > start ? end : undefined
  const label = lineEnd ? `${filePath}:${start}-${end}` : `${filePath}:${start}`

  event.dataTransfer.setData(HERMES_PATHS_MIME, JSON.stringify([{ line: start, lineEnd, path: filePath }]))
  event.dataTransfer.setData('text/plain', label)
  event.dataTransfer.effectAllowed = 'copy'
}

/** Windowed, syntax-highlighted source. The gutter's line selection produces a
 *  `path:line` composer ref, so it is inert without a `filePath` (artifact
 *  content has no path to reference lines against). */
export function SourceView({ filePath, language, tabId = '', text }: {
  filePath?: string
  language: string
  tabId?: string
  text: string
}) {
  const { t } = useI18n()
  const { clickLines, rootRef, selection } = useLineSelection(filePath, text, tabId)
  const inSelection = (line: number) => selection != null && line >= selection.start && line <= selection.end

  const handleLineClick = (event: ReactMouseEvent, line: number) => {
    if (!filePath) {
      return
    }

    if (event.shiftKey && selection) {
      clickLines({ end: Math.max(selection.end, line), start: Math.min(selection.start, line) })

      return
    }

    if (selection?.start === line && selection.end === line) {
      clickLines(null)

      return
    }

    clickLines({ end: line, start: line })
  }

  const handleDragStart = (event: ReactDragEvent<HTMLElement>, line: number) => {
    if (!filePath) {
      return
    }

    startLineDrag(event, filePath, inSelection(line) && selection ? selection : { end: line, start: line })
  }

  const renderGutterCell = (line: number) => {
    const selected = inSelection(line)

    return (
      <div
        className={cn(
          'h-5 w-9 pr-2 leading-5 tabular-nums transition-colors',
          filePath && 'cursor-pointer',
          // A line-selection highlight, not a status: stays off the ds- status roles.
          selected
            ? 'bg-amber-200/45 text-amber-900 dark:bg-amber-300/20 dark:text-amber-100'
            : filePath && 'hover:text-foreground'
        )}
        data-source-line={line}
        draggable={Boolean(filePath)}
        key={line}
        onClick={event => handleLineClick(event, line)}
        onDragStart={event => handleDragStart(event, line)}
        // Shift-click extends the clicked lines, not the page's text selection.
        onMouseDown={event => event.shiftKey && event.preventDefault()}
        title={filePath ? t.preview.sourceLineTitle : undefined}
      >
        {line}
      </div>
    )
  }

  const Body = wrapsLongLines(language) ? WrappedSource : ScrollingSource

  return (
    <div className="contents" ref={rootRef}>
      <Body language={language} renderGutterCell={renderGutterCell} text={text} theme={SHIKI_THEME} />
    </div>
  )
}

/** Code: every row is one fixed-height line, scrolled sideways when long. */
function ScrollingSource({ language, renderGutterCell, text, theme }: SourceBodyProps) {
  const { ref: selectAllRef, ...selectAllProps } = usePreviewSelectAll(text)
  const chunks = useMemo(() => chunkTextLines(text, SOURCE_CHUNK_LINES), [text])
  const lastChunk = chunks.at(-1)
  const totalLines = lastChunk ? lastChunk.start + lastChunk.lines.length : 0
  const findRows = useMemo(() => chunks.flatMap(chunk => chunk.lines), [chunks])

  const { afterRows, beforeRows, endChunk, onScroll, scrollerRef, startChunk } = useFixedRowWindow({
    findRows,
    overscanRows: SOURCE_OVERSCAN_LINES,
    rowPx: SOURCE_LINE_PX,
    rowsPerChunk: SOURCE_CHUNK_LINES,
    totalRows: totalLines
  })

  const visibleChunks = chunks.slice(startChunk, endChunk + 1)

  return (
    <div
      className="h-full overflow-auto"
      onScroll={onScroll}
      ref={node => {
        scrollerRef.current = node

        return selectAllRef(node)
      }}
      {...selectAllProps}
    >
      <div className="grid min-w-max grid-cols-[auto_minmax(0,1fr)] font-mono text-[0.7rem] leading-relaxed">
        {beforeRows > 0 && <div aria-hidden className="col-span-2" style={{ height: beforeRows * SOURCE_LINE_PX }} />}
        {visibleChunks.map(chunk => (
          <Fragment key={chunk.start}>
            <div className="select-none text-right text-muted-foreground/55">
              {chunk.lines.map((_lineText, offset) => renderGutterCell(chunk.start + offset + 1))}
            </div>
            <div
              className="preview-source-code min-w-0 [&_pre]:m-0"
              data-find-row-start={chunk.start}
              data-selectable-text="true"
            >
              <ShikiHighlighter code={chunk.text} language={language || 'text'} theme={theme} />
            </div>
          </Fragment>
        ))}
        {afterRows > 0 && <div aria-hidden className="col-span-2" style={{ height: afterRows * SOURCE_LINE_PX }} />}
      </div>
    </div>
  )
}

export type PreviewViewMode = 'diff' | 'rendered' | 'source'

/** The editor state a (re)mounted preview starts from: the draft parked in the
 *  store when its body last unmounted dirty, else a clean read view. */
function restoredDraft(tabId: string) {
  const parked = previewDraft(tabId)

  return parked ? { ...parked, editing: true } : { baseline: '', draft: '', editing: false, scope: '' }
}

class FileRenamedDuringSaveError extends Error {
  constructor() {
    super('This file was renamed while saving. Save again to write to the new path.')
    this.name = 'FileRenamedDuringSaveError'
  }
}

async function runCoordinatedFileSave(options: {
  baseline: string
  draftRef: React.RefObject<string>
  filePath: string
  filePathRef: React.RefObject<string>
  force: boolean
  saveScope: string
  saveScopeChangedMessage: string
  saveTarget: PreviewTarget
  sessionId?: string
  source?: TextFileSource
}): Promise<{ disk: DiskText; kind: 'conflict' } | { kind: 'saved'; writtenDraft: string }> {
  const { baseline, draftRef, filePath, filePathRef, force, saveScope, saveScopeChangedMessage, saveTarget, sessionId, source } =
    options
  const saveRouteKey = desktopFsRequestRouteKey({ sessionScope: { sessionId } })
  const startFileRenameSeq = getFileRenameSeq()

  const requireEditorOwner = () => {
    if (
      fileEditScopeKey() !== saveScope ||
      desktopFsRequestRouteKey({ sessionScope: { sessionId } }) !== saveRouteKey
    ) {
      throw new Error(saveScopeChangedMessage)
    }
  }

  const requirePathUnchanged = () => {
    if (
      filePathRef.current !== filePath ||
      isPreviewTargetRetargeted(saveTarget) ||
      wasFilePathRenamedSince(startFileRenameSeq, saveRouteKey, filePath)
    ) {
      throw new FileRenamedDuringSaveError()
    }
  }

  return withFileSaveLock(saveRouteKey, filePath, async () => {
    requireEditorOwner()
    requirePathUnchanged()

    // Stale-on-disk guard: re-read what's on disk now and compare to the
    // snapshot the user started from. If something changed underneath (an
    // agent edit, a delete, an external save), don't clobber it silently —
    // surface the choice. `force` is the user picking "overwrite" from that
    // banner. A restored draft can be saved before (or without) a successful
    // load, so the write takes this read's metadata, and an unreadable file
    // stops the save with the draft kept.
    let current: Awaited<ReturnType<typeof readTextPreview>> | null = null
    let readError: unknown = null

    try {
      current = await readTextPreview(filePath, sessionId)
    } catch (error) {
      // A gateway answers a missing file with a 404.
      const missing = error instanceof DesktopFileMissingError || /(?:^\s*|error:\s*)404:/i.test(String(error))
      readError = missing || (force && source) ? null : error
    }

    requireEditorOwner()
    requirePathUnchanged()

    if (readError) {
      throw readError
    }

    if (!force && (!current || current.binary || (current.text ?? '') !== baseline)) {
      return { disk: current, kind: 'conflict' }
    }

    // Sample the live draft immediately before writing so keystrokes typed
    // during a slow conflict read are included in the saved bytes.
    const writtenDraft = draftRef.current
    await writeDesktopFileText(filePath, writtenDraft, { sessionId }, current ?? source, saveTarget.agentFile)
    requirePathUnchanged()

    return { kind: 'saved', writtenDraft }
  })
}

function useInPlaceRenameReset(
  filePath: string,
  target: PreviewTarget,
  onReset: (fileChanged: boolean) => void,
  onInPlaceRename: () => void
) {
  const prevFilePathRef = useRef(filePath)
  const targetRef = useRef(target)
  const onResetRef = useRef(onReset)
  const onInPlaceRenameRef = useRef(onInPlaceRename)
  targetRef.current = target
  onResetRef.current = onReset
  onInPlaceRenameRef.current = onInPlaceRename

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- tracks previous filePath prop (not an atom) to detect in-place renames
  useEffect(() => {
    const fileChanged = prevFilePathRef.current !== filePath
    const isInPlaceRename = fileChanged && isRenamedPreviewTarget(targetRef.current, prevFilePathRef.current)
    prevFilePathRef.current = filePath

    if (isInPlaceRename) {
      onInPlaceRenameRef.current()
    } else {
      onResetRef.current(fileChanged)
    }
    // Keyed on file IDENTITY only: a reload tick re-reads the file (load effect)
    // but must not reset an edit in progress.
  }, [filePath])
}

/** "Show in Explorer" for the previewed file, when its chat's agent runs on this computer. */
export function PreviewShowInFolder({ className, filePath, sessionId }: PreviewFileRef & { className?: string }) {
  const origin = useMemo(() => ({ sessionId }), [sessionId])

  return <ShowInFolderFrom className={cn('size-5', className)} origin={origin} path={filePath} />
}

interface PreviewFileRef {
  filePath: string
  sessionId?: string
}

/** What every view of a file offers: where it is on disk and its saved versions. */
export function PreviewFileActions(file: PreviewFileRef) {
  return (
    <>
      <PreviewShowInFolder {...file} />
      <FileHistoryButton {...file} />
    </>
  )
}

/** A PDF's own toolbar owns its corners, so the file's buttons sit in a header. */
function PdfHeader(file: PreviewFileRef) {
  return <PreviewModeSwitcher active="rendered" modes={[]} onSelect={() => {}} trailing={<PreviewFileActions {...file} />} />
}

function PreviewTrailingActions({ canEdit, filePath, isMarkdown, mode, onEdit, sessionId, text, truncated }: {
  canEdit: boolean
  filePath: string
  isMarkdown: boolean
  mode: PreviewViewMode
  onEdit: () => void
  sessionId?: string
  text: string
  truncated?: boolean
}) {
  const { t } = useI18n()
  // Export works on the whole rendered report, never a truncated read.
  const exportable = isMarkdown && mode === 'rendered' && !truncated

  return (
    <>
      <PreviewFileActions filePath={filePath} sessionId={sessionId} />
      {exportable && <ReportExportMenu filePath={filePath} sessionId={sessionId} text={text} />}
      {canEdit && (
        <Tip label={<TipKeybindLabel actionId="view.editPreview" text={t.preview.edit} />}>
          <button
            className="flex items-center gap-1 text-[0.625rem] font-bold text-muted-foreground underline-offset-4 transition-colors hover:text-foreground"
            onClick={onEdit}
            type="button"
          >
            <Pencil className="size-3" />
            {t.preview.edit}
          </button>
        </Tip>
      )}
    </>
  )
}

function FilePreviewWarning({ target, state, onSelectRendered, showHistory, showSource }: {
  target: PreviewTarget
  state: LocalPreviewState
  onSelectRendered?: () => void
  showHistory: () => void
  showSource: () => void
}) {
  const { t } = useI18n()
  const binary = target.binary || state.binary
  const size = target.byteSize || state.byteSize

  if (!binary && target.transient && !target.dataUrl && onSelectRendered) {
    return (
      <PreviewEmptyState
        body={`${target.label} · ${formatBytes(size)}`}
        primaryAction={{ label: t.preview.previewAnyway, onClick: onSelectRendered }}
        secondaryAction={{ label: t.preview.source, onClick: showSource }}
        title={t.preview.largeTitle}
        tone="warning"
      />
    )
  }

  return (
    <PreviewEmptyState
      body={binary ? t.preview.binaryBody(target.label) : t.preview.largeBody(target.label, formatBytes(size))}
      primaryAction={{ label: t.preview.previewAnyway, onClick: showSource }}
      secondaryAction={{ label: t.preview.versionHistory.title, onClick: showHistory }}
      title={binary ? t.preview.binaryTitle : t.preview.largeTitle}
      tone="warning"
    />
  )
}

/** Says why the pane does not offer the file as it is on disk. */
function PreviewNotice({ lossy, truncated }: Pick<LocalPreviewState, 'lossy' | 'truncated'>) {
  const { t } = useI18n()

  if (!lossy && !truncated) {
    return null
  }

  return (
    <div className="border-b border-border/60 bg-muted/35 px-3 py-1.5 text-[0.68rem] text-muted-foreground">
      {truncated ? t.preview.truncated : t.preview.notUtf8}
    </div>
  )
}

// Editing is only offered for whole, readable text within the save cap (8 MB) —
// never images, binaries, files whose tail was truncated, or files that are not UTF-8.
function canEditTextPreview(isText: boolean, isImage: boolean, blockedByTarget: boolean | undefined, state: LocalPreviewState, writing: boolean) {
  return (
    !writing &&
    isText &&
    !isImage &&
    !blockedByTarget &&
    state.text !== undefined &&
    !state.truncated &&
    !state.binary &&
    !state.lossy &&
    (state.byteSize ?? 0) <= TEXT_PREVIEW_MAX_BYTES
  )
}

function buildTextPreviewState(
  result: Awaited<ReturnType<typeof readTextPreview>>,
  fallbackLanguage: string | undefined,
  forcePreview: boolean
): { shouldBlock: boolean; state: LocalPreviewState } {
  const shouldBlock = !forcePreview && (result.binary || (result.byteSize ?? 0) > TEXT_PREVIEW_MAX_BYTES)

  return {
    shouldBlock,
    state: {
      binary: result.binary,
      byteSize: result.byteSize,
      language: result.language || fallbackLanguage || 'text',
      loading: false,
      lossy: !result.binary && !result.truncated && lostBytes(result),
      source: { exactWrites: result.exactWrites, path: result.path },
      text: shouldBlock ? undefined : result.text,
      truncated: result.truncated
    }
  }
}

async function loadOptionalFileDiff(filePath: string, sessionId?: string): Promise<string> {
  try {
    // The machine the text was read from: the same path here can be another checkout.
    const scope = { owner: desktopFsSessionOwner({ sessionId }) }
    const root = await desktopGitRoot(filePath, scope)

    return root ? await desktopFileDiff(root, filePath, scope) : ''
  } catch {
    return ''
  }
}

function textPreviewModes(isMarkdown: boolean, diff: string | undefined, userMode: PreviewViewMode | null, htmlSource: boolean) {
  const hasDiff = Boolean(diff?.trim())
  // Order the toggle reads left→right; default lands on the most useful view.
  const modes: PreviewViewMode[] = []

  if (isMarkdown || htmlSource) {
    modes.push('rendered')
  }

  modes.push('source')

  if (hasDiff) {
    modes.push('diff')
  }

  const autoMode: PreviewViewMode = hasDiff ? 'diff' : isMarkdown ? 'rendered' : 'source'
  // The pane hands an HTML file over only once Source was picked; that pick
  // outranks the diff-first default.
  const mode: PreviewViewMode = userMode && modes.includes(userMode) ? userMode : htmlSource ? 'source' : autoMode

  return { mode, modes }
}

export function LocalFilePreview({ autoReloadKey = 0, initialSource = false, onClose, onSelectRendered, reloadKey, sessionId, tabId = '', target }: {
  autoReloadKey?: number
  initialSource?: boolean
  onClose?: () => void
  onSelectRendered?: () => void
  reloadKey: number
  sessionId?: string
  /** The tab an unsaved draft belongs to; without one it lives only in this body. */
  tabId?: string
  target: PreviewTarget
}) {
  const { t } = useI18n()
  const [state, setState] = useState<LocalPreviewState>({ loading: true })
  const [forcedPath, setForcedPath] = useState<string | null>(initialSource ? filePathForTarget(target) : null)
  const [pdfError, setPdfError] = useState<string>()
  const [pdfUrl, setPdfUrl] = useState<string>()
  // User-picked view; null = auto (diff when changed, else rendered markdown,
  // else source). Reset when the previewed file changes.
  const [userMode, setUserMode] = useState<null | PreviewViewMode>(null)
  // Spot-editor state. The editor owns its buffer (keyed by `editorKey`); the
  // live draft + the snapshot the user started from live in refs so typing
  // never re-renders this (large) component — `dirty` is the only render-worthy
  // signal and it flips just once when crossing the clean↔dirty boundary.
  // `selfReload` re-runs the load after a save without the parent.
  // A draft parked when this body unmounted dirty (session switch, tab eviction) comes back on mount.
  const [restored] = useState(() => restoredDraft(tabId))
  const [editing, setEditing] = useState(restored.editing)
  const editingRef = useRef(editing)
  editingRef.current = editing
  const editStartAutoKeyRef = useRef(0)
  const draftRef = useRef(restored.draft)
  const baselineRef = useRef(restored.baseline)
  const editorScopeRef = useRef(restored.scope)
  const [dirty, setDirty] = useState(restored.editing)
  const [editorKey, setEditorKey] = useState(0)
  const [saving, setSaving] = useState(false)
  // The file whose write has not answered yet, even when its editor was closed meanwhile. It cannot be
  // edited again before that: the new edit would start on the text from before the save.
  const [writingPath, setWritingPath] = useState<null | string>(null)
  const stayOpenRef = useRef(false) // Overwrite finishes a stopped save, and stays or leaves as that one would have.
  const [savedEdit, setSavedEdit] = useState<null | number>(null) // The `editorKey` of an edit that has saved.
  const [saveError, setSaveError] = useState<null | string>(null)
  const [selfReload, setSelfReload] = useState(0)
  const readViewRef = useRef<HTMLDivElement>(null)
  const placeRef = useRef<null | ReadingPlace>(null)
  const fsCacheKey = desktopFsCacheKey(useStore($connection))
  const filePath = filePathForTarget(target)
  const forcePreview = forcedPath === filePath
  const filePathRef = useRef(filePath)
  filePathRef.current = filePath
  const renameAbortErrorRef = useRef(false)
  const isImage = target.previewKind === 'image'
  const isPdf = target.previewKind === 'pdf'

  const { conflict, editorRef, forgetMerges, keepBoth, raiseConflict, savingRef, setConflict, trackMerges } = useDiskConflict({
    autoReloadKey, baselineRef, draftRef, editingRef, editorScopeRef, filePath, filePathRef, readText: readTextPreview, sessionId, setSelfReload
  })

  useInPlaceRenameReset(
    filePath,
    target,
    fileChanged => {
      if (fileChanged) {
        setForcedPath(null)
      }

      const parked = restoredDraft(tabId)
      setUserMode(null)
      setEditing(parked.editing)
      setDirty(parked.editing)
      setSaving(false)
      renameAbortErrorRef.current = false
      setSaveError(null)
      setConflict(null)
      draftRef.current = parked.draft
      baselineRef.current = parked.baseline
      editorScopeRef.current = parked.scope
    },
    () => {
      setForcedPath(previous => (previous === null ? null : filePath))
      if (renameAbortErrorRef.current) {
        renameAbortErrorRef.current = false
      } else {
        setSaveError(null)
      }
    }
  )

  // A watch rechecks the same document. Manual reloads and changes of owner or file start a new one.
  const textKey = JSON.stringify([fsCacheKey, sessionId, filePath, target.url, target.previewKind, forcePreview, reloadKey])

  useEffect(() => {
    const fragment = pendingHeadings.get(target)

    if (
      !fragment ||
      editing ||
      state.textKey !== textKey ||
      state.text === undefined ||
      state.language !== 'markdown'
    ) {
      return
    }

    // A reused tab may show source, and a late diff must not hide the heading.
    if (userMode !== 'rendered') {
      setUserMode('rendered')

      return
    }

    const root = readViewRef.current?.querySelector('[data-preview-markdown]')

    if (root) {
      pendingHeadings.delete(target)
      scrollPreviewHeading(root, fragment)
    }
  }, [editing, state.language, state.text, state.textKey, target, textKey, userMode])

  // In source mode HTML files take the same path as plain text files; the
  // pane owns the rendered (webview) mode. `previewKind === 'binary'` arrives
  // when the file is forcibly previewed past the binary refusal screen.
  const isText = target.previewKind === 'text' || target.previewKind === 'binary' || target.previewKind === 'html'

  const blockedByTarget = !isImage && !isPdf && !forcePreview && (target.binary || target.large)

  useEffect(() => {
    let active = true

    async function load() {
      if (blockedByTarget) {
        setState({ loading: false })

        return
      }

      if (!isImage && !isPdf && !isText) {
        setState({ loading: false })

        return
      }

      // Keep the scroller mounted during the browser watch's initial reconciliation.
      setState(prev => (prev.textKey === textKey && prev.language === 'markdown' ? prev : { loading: true }))

      try {
        if (isImage || isPdf) {
          const dataUrl = await resolveBinaryPreviewDataUrl(
            filePath,
            target.dataUrl,
            reloadKey > 0 || selfReload > 0,
            sessionId
          )

          if (active) {
            setState({ dataUrl, loading: false })
          }

          return
        }

        const result = await readTextPreview(filePath, sessionId, forcePreview)

        if (!active) {
          return
        }

        const { shouldBlock, state: nextState } = buildTextPreviewState(result, target.language, forcePreview)
        setState({ ...nextState, textKey })

        if (!shouldBlock) {
          const diff = await loadOptionalFileDiff(filePath, sessionId)

          if (active && diff.trim()) {
            setState(prev => (prev.text === result.text ? { ...prev, diff } : prev))
          }
        }
      } catch (error) {
        if (!active) {
          return
        }

        const missing = error instanceof DesktopFileMissingError

        if (missing) {
          markPreviewTabMissing(tabId || target.url)
        }

        setState({
          error: error instanceof Error ? error.message : String(error),
          loading: false,
          missing
        })
      }
    }

    void load()

    return () => {
      active = false
    }
  }, [
    blockedByTarget,
    filePath,
    forcePreview,
    fsCacheKey,
    isImage,
    isPdf,
    isText,
    reloadKey,
    selfReload,
    sessionId,
    tabId,
    target.dataUrl,
    target.language,
    target.url,
    textKey
  ])

  useEffect(() => {
    setPdfUrl(undefined)
    setPdfError(undefined)

    if (!isPdf || !state.dataUrl) {
      return
    }

    // Chromium's PDF viewer is blank for large data: URLs in an iframe. Use a
    // blob URL instead, and revoke it when the target or loaded bytes change.
    if (typeof URL.createObjectURL !== 'function') {
      setPdfError('PDF preview requires object URL support')

      return
    }

    let objectUrl: string

    try {
      objectUrl = URL.createObjectURL(pdfDataUrlToBlob(state.dataUrl))
      setPdfUrl(objectUrl)
    } catch (error) {
      setPdfError(error instanceof Error ? error.message : String(error))

      return
    }

    return () => URL.revokeObjectURL(objectUrl)
  }, [isPdf, state.dataUrl])

  const sourceLanguage = shikiLanguageForFilename(filePath) || state.language || 'text'
  const canEdit = canEditTextPreview(isText, isImage, blockedByTarget, state, writingPath === filePath)

  // Per-keystroke: update the draft ref (no render) and only set `dirty` when it
  // actually changes — React bails on an identical value, so a long typing run
  // triggers a single re-render at most.
  // Mirrored into the store (a Map write, no render) so an unmount at any
  // moment keeps the latest text and the disk text it is compared against.
  // While a save is writing, the old baseline is about to leave the disk, so
  // text undone back to it is still an edit to keep.
  const parkDraft = useCallback(() => {
    const { current: draft } = draftRef
    const { current: baseline } = baselineRef
    setPreviewDraft(tabId, draft === baseline && !savingRef.current ? null : { baseline, draft, scope: editorScopeRef.current })
  }, [savingRef, tabId])

  const handleEditorChange = useCallback(
    (value: string) => {
      draftRef.current = value
      const next = savingRef.current || value !== baselineRef.current
      setDirty(prev => (prev === next ? prev : next))
      parkDraft()
    },
    [parkDraft, savingRef]
  )

  // Leaving edit mode, or reaching a clean buffer, drops the parked draft.
  // Deliberately no unmount cleanup: an unmount while dirty is exactly the
  // case the parked draft exists for. Closing the tab forgets it.
  useEffect(() => {
    if (!editing || !dirty) {
      setPreviewDraft(tabId, null)
    }
  }, [tabId, editing, dirty])

  const beginEdit = () => {
    editStartAutoKeyRef.current = autoReloadKey
    placeRef.current = readingPlace(readViewRef.current)
    const text = state.text ?? ''
    editorScopeRef.current = fileEditScopeKey()
    baselineRef.current = text
    draftRef.current = text
    forgetMerges()
    setDirty(false)
    setEditorKey(key => key + 1)
    setSaving(false)
    setSaveError(null)
    setConflict(null)
    setEditing(true)
  }

  usePreviewEditShortcut(readViewRef, canEdit, beginEdit)

  // Drops the loaded text together with the editor: it is older than the file now, and an Edit
  // pressed before the reload starts would open on it.
  const closeAndReload = () => {
    setEditing(false)
    setState({ loading: true })
    setSelfReload(n => n + 1)
  }

  // A restored draft can be older than the file just loaded, and no `conflict` says so.
  // A save that keeps the editor open moves the baseline past the loaded text, and it is on disk too.
  const savedTextRef = useRef<string | undefined>(undefined)

  const diskMatches = () =>
    !conflict && [state.text, savedTextRef.current].includes(baselineRef.current) && previewFileIsWatched(sessionId)

  const leaveEdit = useLeaveEdit({ editing, editorApi: editorRef, label: target.label, savingRef, tabId }, () => {
    setSaveError(null)
    setConflict(null)

    // The baseline moves when a save lands while the user types on, which leaves the editor open.
    if (autoReloadKey !== editStartAutoKeyRef.current || baselineRef.current !== state.text) {
      closeAndReload()
    } else {
      setEditing(false)
    }
  })

  const discardAndReload = () => {
    setConflict(null)
    setSaveError(null)
    closeAndReload()
  }

  const saveEdit = async ({ force = false, stayOpen }: SaveRequest) => {
    // The ref, not the state: a queued save starts before the render that shows it, and a second one let in
    // then would take the first one's text for somebody else's change.
    if (savingRef.current) {
      queueSave({ stayOpen })

      return
    }

    stayOpenRef.current = stayOpen
    setSaving(true)
    savingRef.current = true
    renameAbortErrorRef.current = false
    setSaveError(null)

    const savePath = filePath
    const closedMeanwhile = () => !editingRef.current && filePathRef.current === savePath
    let editor: 'closed' | 'open' | 'unsaved' = 'unsaved'
    setWritingPath(savePath)

    try {
      const outcome = await runCoordinatedFileSave({
        baseline: baselineRef.current,
        draftRef,
        filePath: savePath,
        filePathRef,
        force,
        saveScope: editorScopeRef.current,
        saveScopeChangedMessage: t.preview.saveScopeChanged,
        saveTarget: target,
        sessionId,
        source: state.source
      })

      if (closedMeanwhile()) {
        notifyWorkspaceChanged()

        return
      }

      if (outcome.kind === 'conflict') {
        return raiseConflict(outcome.disk)
      }

      editor = 'open'
      baselineRef.current = outcome.writtenDraft
      savedTextRef.current = outcome.writtenDraft
      setSavedEdit(editorKey)
      setConflict(null)
      notifyWorkspaceChanged()

      // Keep the editor open and dirty if the user typed additional edits while
      // the write request was in flight, so those keystrokes are never dropped.
      if (!stayOpen && draftRef.current === outcome.writtenDraft) {
        // At once: a key pressed before a scheduled close would still reach the editor and go down with it.
        editor = 'closed'
        flushSync(() => {
          setDirty(false)
          closeAndReload()
        })
      }
    } catch (error) {
      if (error instanceof FileRenamedDuringSaveError && filePathRef.current === savePath) {
        renameAbortErrorRef.current = true
      }

      setSaveError(error instanceof Error ? error.message : String(error))
    } finally {
      savingRef.current = false
      setSaving(false)
      saveSettled()
      setWritingPath(path => (path === savePath ? null : path))
      setDirty(draftRef.current !== baselineRef.current)

      // This body may have unmounted while the write ran: settle the stored draft
      // as it is now, and leave one the user has since discarded gone.
      const parked = previewDraft(tabId)

      if (parked) {
        const baseline = baselineRef.current
        setPreviewDraft(tabId, parked.draft === baseline ? null : { ...parked, baseline })
      }

      // Cancel came first: what is on disk now is only known from a new read.
      if (editor !== 'closed' && closedMeanwhile()) {
        closeAndReload()
      }

      leaveEdit.saveAnswered(editor === 'open' && filePathRef.current === savePath)
    }
  }

  const { queueSave, saveSettled } = useQueuedSave(filePath, { conflict: conflict !== null, editing, saveError, savingRef }, request => void saveEdit(request))

  // Rendered before the loading/error branches so a background re-read (file
  // watcher, workspace tick) can't unmount the editor and drop the draft. Uses
  // the SAME container + fixed-height header as the read view so entering edit
  // never shifts the body — only the trailing controls and the body swap.
  // Keyed, so it leaves the page whole: without its header the editor grows, and at the end of a file scrolls.
  if (editing) {
    return (
      <div className="flex h-full flex-col overflow-hidden bg-transparent" key="editor">
        <EditHeader
          dirty={dirty}
          onCancel={leaveEdit.requestLeave}
          onSave={() => void saveEdit({ stayOpen: false })}
          saved={savedEdit === editorKey}
          saving={saving}
        />
        <DiskConflictNotice conflict={conflict} onDiscard={discardAndReload} onKeepBoth={keepBoth} onOverwrite={() => void saveEdit({ force: true, stayOpen: stayOpenRef.current })} />
        <SaveError reason={saveError} />
        <EditorPlaceBox place={placeRef}>
          <EditorSelectionToChat dirty={dirty} diskMatches={diskMatches} filePath={filePath} tabId={tabId}>
          <CodeEditor
            apiRef={editorRef}
            filePath={filePath}
            key={editorKey}
            {...resumablePreviewEditor(tabId, draftRef.current)}
            onCancel={leaveEdit.requestLeave}
            onChange={trackMerges(value => handleEditorChange(leaveEdit.typedOn(value)))}
            onSave={() => void saveEdit({ stayOpen: true })}
            onSaveAndClose={() => void saveEdit({ stayOpen: false })}
            startAt={editorStart(placeRef)}
            wrap={wrapsLongLines(sourceLanguage)}
          />
          </EditorSelectionToChat>
        </EditorPlaceBox>
        {leaveEdit.question}
      </div>
    )
  }

  if (state.loading) {
    return <PageLoader label={t.preview.loading} />
  }

  if (state.missing) {
    return (
      <PreviewEmptyState body={t.preview.missingBody(target.label)} title={t.preview.missingTitle} tone="warning" />
    )
  }

  // A preview that can't load (the file was moved or deleted) is a dead end,
  // so it carries its own way out rather than leaving it to the tab strip.
  const closeAction = onClose ? { label: t.common.close, onClick: onClose } : undefined

  if (state.error) {
    return <PreviewEmptyState body={state.error} primaryAction={closeAction} title={t.preview.unavailable} />
  }

  if (pdfError) {
    return <PreviewEmptyState body={pdfError} primaryAction={closeAction} title={t.preview.unavailable} />
  }

  if (
    !isImage &&
    !isPdf &&
    !forcePreview &&
    (target.binary || target.large || state.binary || (state.byteSize ?? 0) > TEXT_PREVIEW_MAX_BYTES)
  ) {
    return (
      <FilePreviewWarning
        onSelectRendered={onSelectRendered}
        showHistory={() => openFileHistory({ path: filePath, storedId: sessionId })}
        showSource={() => setForcedPath(filePath)}
        state={state}
        target={target}
      />
    )
  }

  if (isImage && state.dataUrl) {
    return (
      <div className="relative flex h-full w-full items-center justify-center overflow-auto bg-transparent p-4">
        <div className="absolute right-3 top-3 z-10 flex gap-1 [&>button]:size-7 [&>button]:bg-background/80 [&>button]:backdrop-blur">
          <PreviewFileActions filePath={filePath} sessionId={sessionId} />
        </div>
        <img
          alt={target.label}
          className="max-h-full max-w-full rounded-lg object-contain shadow-sm"
          draggable={false}
          src={state.dataUrl}
        />
      </div>
    )
  }

  if (isPdf && state.dataUrl && pdfUrl) {
    return (
      <div className="flex h-full w-full flex-col overflow-hidden bg-transparent">
        <PdfHeader filePath={filePath} sessionId={sessionId} />
        <iframe
          aria-label={target.label}
          className="min-h-0 w-full flex-1 border-0 bg-white"
          src={pdfUrl}
          title={target.label}
        />
      </div>
    )
  }

  if (isPdf && state.dataUrl) {
    return <PageLoader label={t.preview.loading} />
  }

  if (isText && state.text !== undefined) {
    const isMarkdown = (state.language || target.language) === 'markdown'
    const { mode, modes } = textPreviewModes(isMarkdown, state.diff, userMode, Boolean(onSelectRendered))
    const selectMode = (next: PreviewViewMode) => {
      placeRef.current = null

      if (next === 'rendered' && onSelectRendered) {
        onSelectRendered()
      } else {
        setUserMode(next)
      }
    }

    return (
      <div className="flex h-full flex-col overflow-hidden bg-transparent" ref={readViewRef}>
        <PreviewNotice lossy={state.lossy} truncated={state.truncated} />
        <PreviewModeSwitcher
          active={mode}
          modes={modes}
          onSelect={selectMode}
          trailing={
            <PreviewTrailingActions
              canEdit={canEdit}
              filePath={filePath}
              isMarkdown={isMarkdown}
              mode={mode}
              onEdit={beginEdit}
              sessionId={sessionId}
              text={state.text}
              truncated={state.truncated}
            />
          }
        />
        {/* Find scope for ⌘F while this preview has focus (#174650). */}
        {mode === 'rendered' ? (
          <PreviewSelectAllScroller className="min-h-0 flex-1 overflow-auto outline-none" findScope="preview">
            <MarkdownPreview filePath={filePath} sessionId={sessionId} text={state.text} />
          </PreviewSelectAllScroller>
        ) : (
          // Source owns its select-all (with the full windowed buffer); diff
          // keeps the native one. Focusable (not tabbable) so Escape from the
          // find bar can hand focus back.
          <div className="min-h-0 flex-1 overflow-auto outline-none" data-find-scope="preview" tabIndex={-1}>
            {mode === 'diff' ? (
              <FileDiffPanel
                className="mx-0 mb-0 h-full max-h-none"
                diff={state.diff ?? ''}
                fullText={state.text}
                path={filePath}
                showLineNumbers
              />
            ) : (
              <SourceView filePath={filePath} language={sourceLanguage} tabId={tabId} text={state.text} />
            )}
          </div>
        )}
        <RestoreReadingPlace key={mode} place={placeRef} root={readViewRef} text={state.text} />
      </div>
    )
  }

  return <PreviewEmptyState body={t.preview.noInlineBody(target.mimeType || '')} title={t.preview.noInlineTitle} />
}
