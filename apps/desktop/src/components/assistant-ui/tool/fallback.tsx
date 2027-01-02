'use client'

import { type ToolCallMessagePartProps, useAuiState } from '@assistant-ui/react'
import { useStore } from '@nanostores/react'
import { motion, useReducedMotion } from 'motion/react'
import {
  Children,
  createContext,
  type FC,
  Fragment,
  type PropsWithChildren,
  type ReactNode,
  type RefObject,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState
} from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { AnsiText } from '@/components/assistant-ui/ansi-text'
import { MarkdownImage } from '@/components/assistant-ui/markdown-text'
import { SET_THEME_TOOL, setThemeCall } from '@/components/assistant-ui/theme-picker/args'
import { TimelineTimestamp } from '@/components/assistant-ui/thread/timeline-timestamp'
import { partFolded, TurnWorkFoldContext, workLineAt } from '@/components/assistant-ui/thread/turn-work-fold'
import { useElapsedSeconds } from '@/components/chat/activity-timer'
import { ActivityTimerText } from '@/components/chat/activity-timer-text'
import { CompactMarkdown } from '@/components/chat/compact-markdown'
import { FileDiffPanel } from '@/components/chat/diff-lines'
import { DisclosureRow } from '@/components/chat/disclosure-row'
import {
  SCAFFOLD_GLYPH_CLASS,
  SCAFFOLD_LABEL_CLASS,
  SCAFFOLD_META_CLASS,
  ScaffoldRow
} from '@/components/chat/scaffold-row'
import { ShowInFolder } from '@/components/chat/show-in-folder'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { type ConnectorLogoSubject, ToolServiceLogo } from '@/components/ui/connector-logo'
import { CopyButton } from '@/components/ui/copy-button'
import { DisclosureCaret } from '@/components/ui/disclosure-caret'
import { FadeText } from '@/components/ui/fade-text'
import { FileTypeIcon } from '@/components/ui/file-type-icon'
import { GlyphSpinner } from '@/components/ui/glyph-spinner'
import { ToolIcon } from '@/components/ui/tool-icon'
import { useI18n } from '@/i18n'
import { connectorCalls, mcpTargets } from '@/lib/connector-tools'
import { PrettyLink, LinkifiedText as SharedLinkifiedText, urlSlugTitleLabel } from '@/lib/external-link'
import { AlertCircle, CheckCircle2 } from '@/lib/icons'
import { parseExactJson } from '@/lib/json-precision'
import { keepsWhenWorkFolded } from '@/lib/tool-render-class'
import { toolResultRecord } from '@/lib/tool-result-metadata'
import { toolInputEntries, type ToolInputEntry, toolPrimaryTarget, toolServiceSubject } from '@/lib/tool-service-logo'
import { type EnterAnimationRef, useEnterAnimation } from '@/lib/use-enter-animation'
import { cn } from '@/lib/utils'
import { recordPreviewArtifact } from '@/store/preview-status'
import { sessionCommandApprovalPending } from '@/store/prompts'
import { usePortalShell } from '@/store/shell-variant'
import { $showToolActivity } from '@/store/tool-activity'
import { $toolRowDismissed, dismissToolRow } from '@/store/tool-dismiss'
import { $toolProgressFor, formatToolProgress } from '@/store/tool-progress'
import {
  $anyToolDisclosureOpen,
  $hideCodeDiffs,
  $toolDisclosureOpen,
  $toolViewMode,
  setToolDisclosureOpen,
  type ToolViewMode
} from '@/store/tool-view'

import { isApprovalActivity, isCurrentTurnMessage } from './approval-activity'
import {
  DrawerSummary,
  TOOL_DRAWER_HEIGHT_EASE,
  TOOL_DRAWER_HEIGHT_MS,
  ToolDrawerBody,
  useDrawerMotionInstant
} from './drawer'
import {
  buildToolView,
  clampForDisplay,
  cleanVisibleText,
  CONNECTION_CARD_KEY,
  countDiffLineStats,
  failedCallNeedsUser,
  fileEditDiskPath,
  inlineDiffFromResult,
  isCardTool,
  isFileEditTool,
  isPreviewableTarget,
  isSilentTool,
  looksRedundant,
  parseMaybeObject,
  type SearchResultRow,
  selectMessageRunning,
  toolCopyPayload,
  toolDiffDisclosureId,
  toolEntryDisclosureId,
  type ToolPart,
  type ToolStatus,
  type ToolTitleAction,
  type ToolView
} from './fallback-model'
import { MAX_TOOL_RENDER_CHARS } from './fallback-model/format'
import { isToolCallPart, summarizeToolRun } from './run-summary'
import { ToolRunTrail } from './run-trail'
import {
  ToolOutputPreviewBar,
  type ToolOutputPreviewCopy,
  type ToolOutputPreviewState,
  useToolOutputPreview
} from './tool-output-preview'
import { useTranscriptMcpServerLogos } from './use-transcript-mcp-logos'
import { ranOnUserDevice, UserDeviceBadge, UserDeviceMark } from './user-device-badge'

// `true` when a ToolEntry is rendered inside an embedding wrapper that owns
// the per-row chrome (timer / preview). The flat ToolGroupSlot sets this
// false, so every row currently owns its own chrome; kept as a seam for any
// future embedding surface.
const ToolEmbedContext = createContext(false)
const ToolRunDisclosureContext = createContext<string | null>(null)

/** `true` under a finished tool record shown outside a chat (a group reply's tool rows): it holds only
 *  each call's name, outcome and duration, so every call is one plain row in one counted run, an edit
 *  included (it has no diff to draw by design), and no live chat's approval stands in for it. The chat's
 *  own transcript never sets it. */
export const ToolRecordViewContext = createContext(false)

// A search hit's title is result *content* inside an expanded row, not one of
// the scaffolding lines, so it keeps the brighter secondary grey.
const SEARCH_HIT_TITLE_CLASS =
  'text-[length:var(--conversation-tool-font-size)] font-medium leading-(--conversation-line-height) text-(--ui-text-secondary)'

const TOOL_HEADER_SUBTITLE_CLASS =
  'text-[length:var(--conversation-caption-font-size)] leading-(--conversation-caption-line-height) text-(--ui-text-tertiary)'

const TOOL_HEADER_GLYPH_WRAP_CLASS = cn(SCAFFOLD_GLYPH_CLASS, 'self-center')

// Glass-style section label that sits above any pre/JSON/output block.
// Lowercase tracking + tiny size so it reads as a quiet field label rather
// than a chrome heading. Used for "stdout", "stderr", "Search results", etc.
const TOOL_SECTION_LABEL_CLASS =
  'mb-1 text-[length:calc(0.65rem*var(--conversation-meta-scale,1))] font-medium uppercase tracking-[0.08em] text-(--ui-text-tertiary)'

// Inset scroll surface for any detail body. The expanded tool row owns the
// border; the payload itself is just clipped raw text.
const TOOL_SECTION_SURFACE_CLASS =
  'max-h-20 max-w-full overflow-auto bg-transparent px-2 py-1.5 text-(--ui-text-secondary)'

const TOOL_EXPANDED_SHELL_CLASS = 'rounded-[0.3125rem] border border-(--ui-stroke-tertiary)'

const TOOL_SECTION_PRE_CLASS = cn(
  TOOL_SECTION_SURFACE_CLASS,
  'font-mono text-[length:calc(0.7rem*var(--conversation-meta-scale,1))] leading-relaxed'
)

// Raw args/result dump — reference material, so a notch smaller than a body.
const TOOL_PAYLOAD_PRE_CLASS = cn(
  TOOL_SECTION_SURFACE_CLASS,
  'font-mono text-[length:calc(0.65rem*var(--conversation-meta-scale,1))] leading-relaxed'
)

/**
 * Technical-mode raw payload, behind a chevron disclosure.
 *
 * Collapsed by default — in technical mode every tool row carries one, and
 * expanding them all buries the transcript. Uses `DisclosureCaret` rather than
 * a native `<details>`, whose marker is a browser-drawn triangle matching
 * nothing else here.
 */
function ToolPayloadDisclosure({ args, maxChars, result }: { args: unknown; maxChars?: number; result: unknown }) {
  const [open, setOpen] = useState(false)

  return (
    // `py-0.5` tops up the parent's `p-1.5` to an even block on both edges.
    <div className="max-w-full py-0.5">
      <button
        aria-expanded={open}
        className={cn(
          TOOL_SECTION_LABEL_CLASS,
          'mb-0 flex items-center gap-1 bg-transparent transition-colors hover:text-(--ui-text-secondary)'
        )}
        onClick={() => setOpen(value => !value)}
        type="button"
      >
        <DisclosureCaret className="text-(--ui-text-tertiary)" open={open} size="0.625rem" />
        Tool payload
      </button>
      {open && (
        <pre className={cn(TOOL_PAYLOAD_PRE_CLASS, 'mt-1 whitespace-pre-wrap wrap-anywhere')}>
          {technicalTrace(args, result, maxChars)}
        </pre>
      )}
    </div>
  )
}

interface ToolStatusCopy extends ToolOutputPreviewCopy {
  copyInput: string
  inputLabel: string
  inputTruncated: (shown: number, total: number) => string
  noOutput: string
  outputAlt: string
  outputLabel: string
  statusDone: string
  statusError: string
  statusRecovered: string
  statusRunning: string
}

function prettyTechnicalValue(value: unknown): string {
  if (typeof value === 'string') {
    const trimmed = value.trim()

    if (!trimmed.startsWith('{') && !trimmed.startsWith('[')) {
      return value
    }

    try {
      return JSON.stringify(parseExactJson(value), null, 2)
    } catch {
      return value
    }
  }

  try {
    return JSON.stringify(value, null, 2)
  } catch {
    return String(value)
  }
}

export function technicalTrace(args: unknown, result: unknown, maxChars?: number): string {
  const parts = [
    ['Arguments', args],
    ['Result', result]
  ]
    .filter(([, value]) => value !== undefined && value !== null)
    .map(([label, value]) => `${label}:\n${prettyTechnicalValue(value)}`)

  return clampForDisplay(parts.join('\n\n'), maxChars)
}

function statusGlyph(status: ToolStatus, copy: ToolStatusCopy, label?: string): ReactNode {
  if (status === 'running') {
    return (
      <GlyphSpinner
        ariaLabel={copy.statusRunning}
        className="size-3.5 shrink-0 text-[0.95rem] text-(--ui-text-tertiary)"
        spinner="breathe"
      />
    )
  }

  if (status === 'error') {
    return <AlertCircle aria-label={label ?? copy.statusError} className="size-3.5 shrink-0 text-destructive" />
  }

  if (status === 'warning') {
    return <AlertCircle aria-label={label ?? copy.statusRecovered} className="size-3.5 shrink-0 text-ds-warning" />
  }

  return <CheckCircle2 aria-label={copy.statusDone} className="size-3.5 shrink-0 text-ds-success" />
}

// Leading glyph for any tool-row header. Status (running/error/warning)
// takes precedence; otherwise falls back to the tool's codicon. Returns
// null when neither applies so callers can render unconditionally.
function ToolGlyph({
  copy,
  filePath,
  icon,
  label,
  legendary,
  serviceSubject,
  status
}: {
  copy: ToolStatusCopy
  filePath?: string
  icon?: string
  /** Names the status for assistive tech when the row has a more exact word than the status's own. */
  label?: string
  /** Landed memory write — keep the brain glyph, tint it gold→purple. */
  legendary?: boolean
  serviceSubject?: ConnectorLogoSubject | null
  status?: ToolStatus
}) {
  const defaultIcon =
    icon || serviceSubject ? (
      <ToolIcon
        className={legendary ? 'text-(--tool-memory-legendary-icon)' : 'text-(--ui-text-tertiary)'}
        name={icon ?? 'tools'}
        size="0.875rem"
      />
    ) : null

  const node = status ? (
    statusGlyph(status, copy, label)
  ) : filePath ? (
    <FileTypeIcon className="text-(--ui-text-tertiary)" path={filePath} size="0.875rem" />
  ) : serviceSubject ? (
    <ToolServiceLogo fallback={defaultIcon} size="0.875rem" subject={serviceSubject} />
  ) : (
    defaultIcon
  )

  return node ? (
    <span
      className={cn('tool-glyph', TOOL_HEADER_GLYPH_WRAP_CLASS, legendary && 'tool-memory-legendary-glyph')}
      data-slot="tool-glyph"
    >
      {node}
    </span>
  ) : null
}

// Which status (if any) should pre-empt the tool's icon in the leading
// slot. Success is silent — the row reads as "done" without a checkmark.
function leadingStatus(isPending: boolean, status: ToolStatus): ToolStatus | undefined {
  if (isPending) {
    return 'running'
  }

  return status === 'success' || status === 'notice' ? undefined : status
}

function SearchResultsList({ hits }: { hits: SearchResultRow[] }) {
  return (
    <ol className="m-0 grid grid-cols-1 min-w-0 list-none gap-2.5 p-0">
      {hits.map((hit, index) => {
        const key = `${hit.url || hit.title}-${index}`
        const trimmedTitle = hit.title.trim()

        return (
          <li className="grid grid-cols-1 min-w-0 gap-0.5" key={key}>
            {hit.url ? (
              <PrettyLink
                className={cn(SEARCH_HIT_TITLE_CLASS, 'block max-w-full')}
                fallbackLabel={trimmedTitle || urlSlugTitleLabel(hit.url)}
                href={hit.url}
                label={trimmedTitle || undefined}
              />
            ) : (
              <span className={SEARCH_HIT_TITLE_CLASS}>{trimmedTitle}</span>
            )}
            {hit.snippet && <p className={cn(TOOL_HEADER_SUBTITLE_CLASS, 'm-0 line-clamp-3')}>{hit.snippet}</p>}
          </li>
        )
      })}
    </ol>
  )
}

// Error text is full of filename-shaped tokens (`README.md`, `agent.log`)
// that the bare-domain branch of the shared linkifier mistakes for hosts, and
// pretty links replace the displayed text with a fetched page title — either
// way the painted headline stops matching the raw error string. Match the
// system-message precedent: explicit URLs only, rendered verbatim.
function LinkifiedText({ className, text }: { className?: string; text: string }) {
  return <SharedLinkifiedText className={className} explicitOnly pretty={false} text={cleanVisibleText(text)} />
}

function ToolTitle({
  isPending,
  legendary,
  status,
  title,
  titleAction
}: {
  isPending: boolean
  legendary?: boolean
  status: ToolStatus
  title: string
  titleAction?: ToolTitleAction
}) {
  return (
    <span className="min-w-0 truncate" data-slot="tool-title">
      <FadeText
        className={cn(
          SCAFFOLD_LABEL_CLASS,
          isPending && 'text-(--conversation-scaffold-meta)',
          status === 'error' && 'text-destructive',
          status === 'warning' && 'text-ds-warning',
          legendary && !isPending && 'tool-memory-legendary-title text-transparent'
        )}
      >
        {isPending && titleAction ? (
          <>
            {titleAction.prefix}
            {titleAction.text}
            {titleAction.suffix}
          </>
        ) : (
          title
        )}
      </FadeText>
    </span>
  )
}

function ToolTargetHint({ target, title }: { target: null | string; title: string }) {
  if (!target || title.toLowerCase().includes(target.toLowerCase())) {
    return null
  }

  return (
    <span
      className="min-w-0 max-w-44 shrink truncate text-[length:calc(0.75rem*var(--conversation-meta-scale,1))] leading-(--conversation-line-height) text-(--ui-text-secondary)"
      data-slot="tool-target"
      title={target}
    >
      {target}
    </span>
  )
}

function CodeOutputPreview({ toolName, view }: { toolName: string; view: ToolView }) {
  if (toolName !== 'execute_code' || view.status !== 'success' || !view.subtitle) {
    return null
  }

  return (
    <span
      className="min-w-0 max-w-[40%] shrink-0 truncate text-[length:calc(0.75rem*var(--conversation-meta-scale,1))] text-(--ui-text-secondary)"
      data-slot="tool-code-output"
      title={view.subtitle}
    >
      {view.subtitle}
    </span>
  )
}

function ToolDismissButton({ disclosureId, label, open }: { disclosureId: string; label: string; open: boolean }) {
  return (
    <Button
      aria-label={label}
      className={cn(
        'size-5 rounded-md text-(--ui-text-tertiary) transition-opacity hover:text-(--ui-text-primary) hover:opacity-100',
        open
          ? 'opacity-80'
          : 'opacity-0 group-hover/disclosure-row:opacity-80 group-focus-within/disclosure-row:opacity-80'
      )}
      onClick={event => {
        event.stopPropagation()
        dismissToolRow(disclosureId)
      }}
      size="icon-xs"
      type="button"
      variant="ghost"
    >
      <Codicon name="close" size="0.75rem" />
    </Button>
  )
}

function splitDetailSections(detail: string | undefined, status: ToolStatus): { body: string; summary: string } {
  if (!detail) {
    return { body: '', summary: '' }
  }

  if (status !== 'error') {
    return { body: detail, summary: '' }
  }

  const chunks = detail
    .split(/\n\s*\n+/)
    .map(chunk => chunk.trim())
    .filter(Boolean)
  const [summary = '', ...rest] = chunks

  return { body: rest.join('\n\n').trim(), summary }
}

function useServiceInputInfo(
  serviceSubject: ConnectorLogoSubject | null,
  showPayload: boolean,
  isFileEdit: boolean,
  part: ToolPart
) {
  const { args, toolName } = part
  const inputEntries = useMemo(() => {
    if (showPayload) {
      return []
    }

    if (toolName === 'execute_code') {
      const { code } = parseMaybeObject(args)

      return typeof code === 'string' && code.trim() ? [{ key: 'code', value: code, multiline: true }] : []
    }

    return serviceSubject ? toolInputEntries(args) : []
  }, [args, serviceSubject, showPayload, toolName])
  const primaryTarget = useMemo(
    () => (serviceSubject && !isFileEdit ? toolPrimaryTarget(args) : null),
    [args, isFileEdit, serviceSubject]
  )

  return { hasInputSection: inputEntries.length > 0, inputEntries, primaryTarget }
}

/** Where a failed app call stopped ("Not sent", "Outcome unknown"), beside the row's title once it settles. */
function ToolOutcomeLabel({ isPending, label }: { isPending: boolean; label?: string }) {
  if (isPending || !label) {
    return null
  }

  return (
    <span className={SCAFFOLD_META_CLASS} data-slot="tool-outcome">
      {label}
    </span>
  )
}

interface ToolEntryProps {
  part: ToolPart
}

function useDisclosureOpen(disclosureId: string, fallbackOpen = false): boolean {
  const persistedOpen = useStore($toolDisclosureOpen(disclosureId))

  return persistedOpen ?? fallbackOpen
}

/** A running row's trailing meta: live MCP progress (`42% · message`, when the server sends it) + the timer. */
function ToolRunningMeta({ seconds, toolCallId = '' }: { seconds: number; toolCallId?: string }) {
  const sessionId = useStore(useSessionView().$runtimeId) ?? ''
  const progress = useMemo(() => $toolProgressFor(sessionId, toolCallId), [sessionId, toolCallId])
  const progressText = formatToolProgress(useStore(progress))

  return (
    <>
      {progressText && (
        <span className={cn(SCAFFOLD_META_CLASS, 'max-w-64 truncate')} data-slot="tool-progress" title={progressText}>
          {progressText}
        </span>
      )}
      <ActivityTimerText className={SCAFFOLD_META_CLASS} seconds={seconds} />
    </>
  )
}

function hasExpandableToolContent(options: {
  hasInputSection: boolean
  hasSearchHits: boolean
  isTruncatedPreview: boolean
  showDetail: boolean
  showInlineDiff: boolean
  showPayload: boolean
  summaryOnly: boolean
  view: ToolView
}): boolean {
  const {
    hasInputSection,
    hasSearchHits,
    isTruncatedPreview,
    showDetail,
    showInlineDiff,
    showPayload,
    summaryOnly,
    view
  } = options

  return (
    !summaryOnly &&
    Boolean(
      view.imageUrl ||
      showInlineDiff ||
      showDetail ||
      hasInputSection ||
      hasSearchHits ||
      view.stdout ||
      view.stderr ||
      view.terminalCommand ||
      view.terminalExitCode !== undefined ||
      showPayload ||
      isTruncatedPreview
    )
  )
}

/**
 * A completed file edit with no diff to review is a bare, unexpandable row.
 * This is almost always a `write_file` create after a reload: only `patch`
 * persists its diff in the tool result, so creates rehydrate diff-less and
 * read like dead duplicates of the real diff row. Hide them — but keep
 * in-flight writes (activity) and failures (errors) visible. A finished
 * record outside a chat has no diff by design, so there an edit stays a row.
 */
function useHidesUndrawnEdit(settledEdit: boolean, view: { inlineDiff?: string; status: ToolStatus }): boolean {
  const recordView = useContext(ToolRecordViewContext)

  return settledEdit && view.status !== 'error' && !view.inlineDiff && !recordView
}

/** A record holds no arguments or result, so its rows never offer the technical payload (it would
 *  show the runtime's empty placeholders as if they were the call's). */
function useRowToolViewMode(): ToolViewMode {
  const mode = useStore($toolViewMode)

  return useContext(ToolRecordViewContext) ? 'product' : mode
}

/** An edit drawn as one (diff card, path title, no duration). A record's edit has no diff by design,
 *  so there it is a plain row: label, outcome and duration. */
function useIsDrawnFileEdit(toolName: string): boolean {
  const recordView = useContext(ToolRecordViewContext)

  return !recordView && isFileEditTool(toolName)
}

/** A record stores no output, so its rows never show a preview bar or "Show all", nor fetch a full
 *  output (a chat's row id would name another session's message). */
function useRowOutputPreview(
  part: Pick<ToolPart, 'result' | 'resultRowId' | 'resultTruncated'>
): ToolOutputPreviewState {
  const recordView = useContext(ToolRecordViewContext)

  return useToolOutputPreview(recordView ? { result: part.result } : part)
}

/** The controls at the right of a tool row. Only a finished file edit whose row is open looks its file up
 *  on disk (`shows`: all three hold): a long chat holds many closed rows. */
function rowActions(shows: readonly boolean[], edited: ToolPart, dismiss: ReactNode): ReactNode {
  return shows.every(Boolean) ? (
    <>
      <ShowInFolder
        className="size-5"
        path={fileEditDiskPath(parseMaybeObject(edited.args), toolResultRecord(edited))}
      />
      {dismiss}
    </>
  ) : (
    dismiss
  )
}

function ToolEntry({ part }: ToolEntryProps) {
  const { t } = useI18n()
  const copy = t.assistant.tool
  const statusCopy = t.statusStack
  const messageId = useAuiState(s => s.message.id)
  const messageRunning = useAuiState(selectMessageRunning)
  const embedded = useContext(ToolEmbedContext)
  const runDisclosureId = useContext(ToolRunDisclosureContext)
  const toolViewMode = useRowToolViewMode()
  const hideCodeDiffs = useStore($hideCodeDiffs)
  const instantMotion = useDrawerMotionInstant()
  const toggleRef = useRef<HTMLButtonElement>(null)

  // `ToolFallback` rebuilds the `part` wrapper each render, defeating the memos
  // below and re-running buildToolView (full JSON.stringify of result) on every
  // stream delta — the freeze on big `/learn` runs. Re-derive a stable part from
  // the referentially-stable args/result so the memos hold across deltas.
  const {
    args,
    completedAt,
    innerToolName,
    interrupted,
    isError,
    labelPreview,
    result,
    resultBytes,
    resultChars,
    resultRowId,
    resultTruncated,
    toolResultMetadata,
    timestamp,
    toolCallId,
    toolName
  } = part

  // The session whose transcript this row is IN, which is not necessarily the
  // primary one: a tool row inside a session tile must target that tile's session.
  const {
    $cwd: $sessionCwd,
    $runtimeId: $sessionRuntimeId,
    $storedId: $sessionStoredId,
    $messages: $sessionMessages
  } = useSessionView()

  const preview = useRowOutputPreview({ result, resultRowId, resultTruncated })
  const { effectiveResult, isTruncatedPreview, maxRenderChars } = preview

  const stablePart = useMemo<ToolPart>(
    () => ({
      args,
      completedAt,
      innerToolName,
      interrupted,
      isError,
      labelPreview,
      result: effectiveResult,
      resultBytes,
      resultChars,
      resultRowId,
      resultTruncated: isTruncatedPreview,
      toolResultMetadata,
      timestamp,
      toolCallId,
      toolName,
      type: 'tool-call'
    }),
    [
      args,
      completedAt,
      effectiveResult,
      innerToolName,
      interrupted,
      isError,
      isTruncatedPreview,
      labelPreview,
      resultBytes,
      resultChars,
      resultRowId,
      toolResultMetadata,
      timestamp,
      toolCallId,
      toolName
    ]
  )

  const isPending = messageRunning && effectiveResult === undefined && completedAt === undefined
  const mcpServerLogos = useTranscriptMcpServerLogos()
  const serviceSubject = useMemo(
    () => toolServiceSubject(toolName, innerToolName, mcpServerLogos),
    [innerToolName, mcpServerLogos, toolName]
  )
  const inlineDiff = useMemo(() => inlineDiffFromResult(toolResultRecord(stablePart)), [stablePart])
  const isFileEdit = useIsDrawnFileEdit(toolName)
  // A file edit showing its inline diff is the deliverable, not activity: it
  // keeps its own disclosure namespace so the next step never retracts it and a
  // reload never strips its open state.
  const disclosureId =
    isFileEdit && inlineDiff
      ? toolDiffDisclosureId(messageId, stablePart)
      : toolEntryDisclosureId(messageId, stablePart)
  const dismissed = useStore($toolRowDismissed(disclosureId))
  const defaultOpen = Boolean(inlineDiff) && !hideCodeDiffs
  const disclosureOpen = useDisclosureOpen(disclosureId, defaultOpen)
  const canDismiss = !isPending && !embedded
  // Only animate entries that mount while their message is actively
  // streaming — historical sessions mount with `messageRunning === false`,
  // so they paint statically without a settle cascade. The wrapping group
  // handles its own enter animation, so embedded children skip it.
  const enterRef = useEnterAnimation(messageRunning && !embedded, `tool-entry:${disclosureId}`)
  // The call's own start, so a chat reopened mid-call goes on counting. A start still ahead of this
  // computer's clock (another machine's stamp) counts from the row's first sight instead.
  const startedAt = useMemo(() => (timestamp && timestamp * 1000 <= Date.now() ? timestamp * 1000 : undefined), [timestamp])
  const elapsed = useElapsedSeconds(isPending, `tool:${disclosureId}`, startedAt)

  // A stopped turn is not evidence that an unobserved tool succeeded. Use a
  // presentation-only completion marker, never manufacture a result.
  const view = useMemo(() => {
    const p =
      !isPending && effectiveResult === undefined
        ? { ...stablePart, completedAt: stablePart.completedAt ?? 0 }
        : stablePart

    return buildToolView(p, inlineDiff)
  }, [effectiveResult, inlineDiff, isPending, stablePart])

  // Keep counts and saved disclosure intent, but never mount code while hidden.
  // Failed edits still expose their explanation.
  const summaryOnly = hideCodeDiffs && isFileEdit && view.status !== 'error'
  const open = disclosureOpen && !summaryOnly
  const showInlineDiff = Boolean(view.inlineDiff) && !hideCodeDiffs
  const showPayload = toolViewMode === 'technical' && !(hideCodeDiffs && isFileEdit)

  // Surface a previewable artifact (HTML file / localhost URL) as a compact link
  // in the composer status stack rather than a bulky inline card. Uses the same
  // detected target the old inline card did. Idempotent + dedup'd, so re-renders
  // don't churn.
  const previewTarget = view.previewTarget

  useEffect(() => {
    if (view.status !== 'success' || !previewTarget || !isPreviewableTarget(previewTarget)) {
      return
    }

    // Read (don't subscribe) session/cwd: this only fires when a previewable
    // target appears, and subscribing re-rendered every tool row on any session
    // or cwd change.
    const sessionId = $sessionRuntimeId.get()

    // A route switch can paint the previous assistant row while these atoms
    // already describe the next chat. Only that chat's own messages may feed it.
    if (sessionId && $sessionMessages.get().some(message => message.id === messageId)) {
      recordPreviewArtifact(sessionId, previewTarget, $sessionCwd.get() || '', $sessionStoredId.get() ?? sessionId)
    }
  }, [$sessionCwd, $sessionRuntimeId, $sessionStoredId, $sessionMessages, messageId, previewTarget, view.status])

  const detailSections = useMemo(() => splitDetailSections(view.detail, view.status), [view.detail, view.status])

  // `looksRedundant` normalizes the FULL (uncapped) detail payload — a
  // read_file / terminal result can be huge. Memoize on the view fields so it
  // recomputes only when the tool's content changes, not on every parent
  // re-render (tool rows re-render on every stream tick of the running message).
  // Compare only the title. A short header preview must never suppress the
  // full output when the user expands the row.
  const detailMatchesTitle = useMemo(() => looksRedundant(view.title, view.detail), [view.title, view.detail])

  const showDetail =
    (!view.inlineDiff || (hideCodeDiffs && view.status === 'error')) &&
    (Boolean(view.stdout || view.stderr) ||
      (view.status === 'error' && Boolean(detailSections.summary || detailSections.body)) ||
      (view.status === 'notice' && Boolean(view.detail)) ||
      (view.status !== 'error' && Boolean(view.detail) && !detailMatchesTitle))

  const renderDetailAsCode =
    view.status !== 'error' &&
    (part.toolName === 'terminal' || part.toolName === 'execute_code' || part.toolName === 'read_file')

  const hasSearchHits = Boolean(view.searchHits?.length)
  const searchResultsLabel = part.toolName === 'web_search' ? 'Search results' : view.detailLabel
  const { hasInputSection, inputEntries, primaryTarget } = useServiceInputInfo(
    serviceSubject,
    showPayload,
    isFileEdit,
    stablePart
  )

  const hasExpandableContent = hasExpandableToolContent({
    hasInputSection,
    hasSearchHits,
    isTruncatedPreview,
    showDetail,
    showInlineDiff,
    showPayload,
    summaryOnly,
    view
  })

  // copyAction reads the uncapped view.detail; clampForDisplay below only bounds
  // what's painted, so the row's Copy button still yields the full output.
  // When the row still holds a server-truncated preview, Copy fetches the full
  // row on demand so the user never copies a clipped snippet.
  const copyAction = useMemo(
    () => (open ? toolCopyPayload(stablePart, view) : { label: '', text: '' }),
    [open, stablePart, view]
  )
  const copyText = useMemo(
    () => (open ? preview.resolveCopyText(stablePart, copyAction.text) : () => Promise.resolve('')),
    [copyAction.text, open, preview, stablePart]
  )

  const diffStats = useMemo(
    () => (isFileEdit && view.inlineDiff ? countDiffLineStats(view.inlineDiff) : null),
    [isFileEdit, view.inlineDiff]
  )

  const showDiffStats = !isPending && Boolean(diffStats && (diffStats.added > 0 || diffStats.removed > 0))

  // Landed memory write gets gold→purple chrome instead of the plain scaffold grey.
  const memoryLegendary = !isPending && part.toolName === 'memory' && view.status === 'success'
  const memoryMetaClass = memoryLegendary ? 'tool-memory-legendary-meta' : undefined

  // The header trailing slot only carries the live duration timer while the
  // tool is running. The copy control used to live here too, but an
  // `opacity-0` (yet still clickable) button straddling the caret/duration made
  // the disclosure caret hard to hit. Copy now lives in the expanded body's
  // top-right, where it can't fight the caret for the right edge.
  const trailing = !embedded ? (
    <span className="flex shrink-0 items-center gap-1.5">
      <TimelineTimestamp className={SCAFFOLD_META_CLASS} completedAt={completedAt} timestamp={timestamp} />
      {isPending && <ToolRunningMeta seconds={elapsed} toolCallId={toolCallId} />}
    </span>
  ) : undefined

  // Once a turn has settled, a hover/focus-revealed dismiss lets the user clear
  // a completed/failed row that would otherwise sit at the tail of the chat.
  // It goes in the in-flow `action` slot (not `trailing`) so it can't overlap
  // the disclosure caret's hit-target — see the comment above `trailing`.
  const hidesUndrawnEdit = useHidesUndrawnEdit(isFileEdit && !isPending, view)
  const dismissAction = canDismiss ? (
    <ToolDismissButton disclosureId={disclosureId} label={statusCopy.dismiss} open={open} />
  ) : undefined

  if (dismissed || hidesUndrawnEdit) {
    return null
  }

  return (
    <div
      className={cn(
        'group/tool-block min-w-0 max-w-full overflow-hidden text-[length:var(--conversation-tool-font-size)] text-(--ui-text-tertiary)',
        open && TOOL_EXPANDED_SHELL_CLASS
      )}
      data-conversation-scaffold=""
      data-file-edit={isFileEdit && open ? '' : undefined}
      data-slot="tool-block"
      data-tool-open={open ? '' : undefined}
      data-tool-row=""
      ref={enterRef}
    >
      <div className={cn(open && 'border-b border-(--ui-stroke-tertiary) px-2 py-1.5')}>
        <DisclosureRow
          action={rowActions([isFileEdit, open, !isPending], stablePart, dismissAction)}
          caretDurationMs={TOOL_DRAWER_HEIGHT_MS}
          caretEase={TOOL_DRAWER_HEIGHT_EASE}
          instantMotion={instantMotion}
          onToggle={
            hasExpandableContent
              ? () => {
                  // Opening a row is newer intent than an earlier group collapse.
                  if (!open && runDisclosureId) {
                    setToolDisclosureOpen(runDisclosureId, true)
                  }

                  setToolDisclosureOpen(disclosureId, !open)
                }
              : undefined
          }
          open={open}
          toggleRef={toggleRef}
          trailing={trailing}
        >
          <span
            className="flex min-w-0 items-center gap-1.5"
            title={isFileEdit && view.subtitle ? view.subtitle : undefined}
          >
            <ToolGlyph
              copy={copy}
              filePath={isFileEdit ? view.subtitle : undefined}
              icon={view.icon}
              label={view.outcomeLabel}
              legendary={memoryLegendary}
              serviceSubject={serviceSubject}
              status={leadingStatus(isPending, view.status)}
            />
            <ToolTitle
              isPending={isPending}
              legendary={memoryLegendary}
              status={view.status}
              title={view.title}
              titleAction={view.titleAction}
            />
            <ToolTargetHint target={primaryTarget} title={view.title} />
            <CodeOutputPreview toolName={toolName} view={view} />
            <ToolOutcomeLabel isPending={isPending} label={view.outcomeLabel} />
            {!isPending && view.countLabel && (
              <span className={cn(SCAFFOLD_META_CLASS, memoryMetaClass)} data-slot="tool-meta">
                {view.countLabel}
              </span>
            )}
            {/* Diff line counts keep the diff palette; they are not success / danger statuses. */}
            {showDiffStats && diffStats && (
              <span className="flex shrink-0 items-center gap-1 font-mono text-[length:calc(0.625rem*var(--conversation-meta-scale,1))] tabular-nums">
                {diffStats.added > 0 && (
                  <span className="text-emerald-600 dark:text-emerald-400">+{diffStats.added}</span>
                )}
                {diffStats.removed > 0 && (
                  <span className="text-rose-600 dark:text-rose-400">−{diffStats.removed}</span>
                )}
              </span>
            )}
            {!isFileEdit && !isPending && view.durationLabel && (
              <span className={cn(SCAFFOLD_META_CLASS, memoryMetaClass)} data-slot="tool-duration">
                {view.durationLabel}
              </span>
            )}
            <UserDeviceBadge args={stablePart.args} innerToolName={innerToolName} toolName={toolName} />
          </span>
        </DisclosureRow>
      </div>
      <ToolDrawerBody focusRef={toggleRef} open={open}>
        <ToolEntryBody
          copy={copy}
          copyAction={{ label: copyAction.label, text: copyText }}
          detailSections={detailSections}
          hasSearchHits={hasSearchHits}
          inputEntries={inputEntries}
          isFileEdit={isFileEdit}
          isPending={isPending}
          isTruncatedPreview={isTruncatedPreview}
          maxRenderChars={maxRenderChars}
          onShowAll={preview.onShowAll}
          part={stablePart}
          previewBytes={resultBytes}
          previewError={preview.previewError}
          previewLoading={preview.previewLoading}
          renderDetailAsCode={renderDetailAsCode}
          searchResultsLabel={searchResultsLabel}
          showDetail={showDetail}
          showInlineDiff={showInlineDiff}
          showPayload={showPayload}
          toolViewMode={toolViewMode}
          view={view}
        />
      </ToolDrawerBody>
    </div>
  )
}

interface ToolDetailBodyProps {
  detailSections: { body: string; summary: string }
  /** Cron rows summarize bounded output (a job, or at most 20 jobs); capping
   *  that in a 5rem scroller only hid the tail of a schedule list behind a
   *  scrollbar nobody asked for (HADESK-575). */
  fullHeight?: boolean
  maxRenderChars?: number
  renderDetailAsCode: boolean
  view: ToolView
}

/** Error text, stdout/stderr split, or a normal detail block — one branch each. */
function ToolDetailBody({ detailSections, fullHeight, maxRenderChars, renderDetailAsCode, view }: ToolDetailBodyProps) {
  const fullHeightClass = fullHeight ? 'max-h-none' : undefined

  return view.status === 'error' ? (
    detailSections.summary || detailSections.body ? (
      <div className="max-w-full text-[length:calc(0.75rem*var(--conversation-meta-scale,1))] leading-relaxed text-destructive">
        {detailSections.summary && <LinkifiedText className="block font-medium" text={detailSections.summary} />}
        {detailSections.body && (
          <pre
            className={cn(
              'max-h-56 overflow-auto whitespace-pre-wrap wrap-anywhere font-mono text-[length:calc(0.7rem*var(--conversation-meta-scale,1))] leading-[1.55] text-(--ui-text-secondary)',
              fullHeightClass,
              detailSections.summary && 'mt-1.5'
            )}
          >
            {clampForDisplay(detailSections.body, maxRenderChars)}
          </pre>
        )}
      </div>
    ) : null
  ) : view.stdout || view.stderr ? (
    // Stdout + stderr split: render both as labeled blocks. stderr
    // is intentionally NOT painted destructive — many CLIs log
    // informational output there.
    <div className="max-w-full text-[length:calc(0.75rem*var(--conversation-meta-scale,1))] leading-relaxed text-(--ui-text-secondary)">
      {view.detailLabel && <p className={TOOL_SECTION_LABEL_CLASS}>{view.detailLabel}</p>}
      {view.stdout && (
        <div className="space-y-0.5">
          {view.stderr && <p className={TOOL_SECTION_LABEL_CLASS}>stdout</p>}
          <pre className={cn(TOOL_SECTION_PRE_CLASS, 'whitespace-pre-wrap wrap-anywhere')}>
            {view.rendersAnsi ? (
              <AnsiText text={clampForDisplay(view.stdout, maxRenderChars)} />
            ) : (
              clampForDisplay(view.stdout, maxRenderChars)
            )}
          </pre>
        </div>
      )}
      {view.stderr && (
        <div className={cn('space-y-0.5', view.stdout && 'mt-1.5')}>
          <p className={TOOL_SECTION_LABEL_CLASS}>stderr</p>
          <pre className={cn(TOOL_SECTION_PRE_CLASS, 'whitespace-pre-wrap wrap-anywhere text-(--ui-text-tertiary)')}>
            {view.rendersAnsi ? (
              <AnsiText text={clampForDisplay(view.stderr, maxRenderChars)} />
            ) : (
              clampForDisplay(view.stderr, maxRenderChars)
            )}
          </pre>
        </div>
      )}
    </div>
  ) : (
    <div
      className="max-w-full text-[length:calc(0.75rem*var(--conversation-meta-scale,1))] leading-relaxed text-(--ui-text-secondary)"
      data-slot="tool-detail"
    >
      {view.detailLabel && <p className={TOOL_SECTION_LABEL_CLASS}>{view.detailLabel}</p>}
      {renderDetailAsCode ? (
        <pre className={cn(TOOL_SECTION_PRE_CLASS, 'whitespace-pre-wrap wrap-anywhere', fullHeightClass)}>
          {view.rendersAnsi ? (
            <AnsiText text={clampForDisplay(view.detail, maxRenderChars)} />
          ) : (
            clampForDisplay(view.detail, maxRenderChars)
          )}
        </pre>
      ) : (
        <CompactMarkdown
          className={cn(TOOL_SECTION_SURFACE_CLASS, 'wrap-anywhere', fullHeightClass)}
          text={clampForDisplay(view.detail, maxRenderChars)}
        />
      )}
    </div>
  )
}

interface ToolEntryBodyProps {
  copy: ToolStatusCopy
  copyAction: { label: string; text: string | (() => Promise<string>) }
  detailSections: { body: string; summary: string }
  hasSearchHits: boolean
  inputEntries: readonly ToolInputEntry[]
  isFileEdit: boolean
  isPending: boolean
  isTruncatedPreview: boolean
  maxRenderChars?: number
  onShowAll?: () => void
  part: ToolPart
  previewBytes?: number
  previewError?: string
  previewLoading: boolean
  renderDetailAsCode: boolean
  searchResultsLabel: string
  showDetail: boolean
  showInlineDiff: boolean
  showPayload: boolean
  toolViewMode: ToolViewMode
  view: ToolView
}

/** Format an input value for display without promising the output Copy button when clipped. */
function clampInputDisplay(value: string, copy: ToolStatusCopy, max = MAX_TOOL_RENDER_CHARS): string {
  if (value.length <= max) {
    return value
  }

  return `${value.slice(0, max)}\n\n${copy.inputTruncated(max, value.length)}`
}

/** Compact monospace input key/value block so clicking a service tool shows what was queried or sent. */
function ToolInputSection({
  copy,
  entries,
  maxRenderChars
}: {
  copy: ToolStatusCopy
  entries: readonly ToolInputEntry[]
  maxRenderChars?: number
}) {
  if (entries.length === 0) {
    return null
  }

  const limit = maxRenderChars ?? MAX_TOOL_RENDER_CHARS
  const hasClippedInput = entries.some(entry => entry.value.length > limit)
  const fullInputText = entries.map(entry => `${entry.key}: ${entry.value}`).join('\n')

  return (
    <div
      className="max-w-full rounded-[0.25rem] border border-(--ui-stroke-tertiary) bg-(--ui-bg-quinary) px-2 py-1.5"
      data-slot="tool-input-section"
    >
      <div className="mb-1 flex items-center justify-between gap-2">
        <p className={cn(TOOL_SECTION_LABEL_CLASS, 'mb-0')}>{copy.inputLabel}</p>
        {hasClippedInput && (
          <CopyButton
            appearance="inline"
            className="h-5 gap-1 rounded-md px-1 text-[length:calc(0.65rem*var(--conversation-meta-scale,1))]"
            iconClassName="size-3"
            label={copy.copyInput}
            showLabel
            side="left"
            stopPropagation
            text={fullInputText}
          />
        )}
      </div>
      <dl className="m-0 grid grid-cols-1 gap-1 font-mono text-[length:calc(0.7rem*var(--conversation-meta-scale,1))] leading-[1.45]">
        {entries.map(entry => (
          <div className={cn('min-w-0', entry.multiline ? 'space-y-0.5' : 'flex items-baseline gap-2')} key={entry.key}>
            <dt className="shrink-0 text-(--ui-text-tertiary)">{entry.key}</dt>
            <dd className="m-0 min-w-0 flex-1 whitespace-pre-wrap wrap-anywhere text-(--ui-text-secondary)">
              {clampInputDisplay(entry.value, copy, limit)}
            </dd>
          </div>
        ))}
      </dl>
    </div>
  )
}

function ToolOutputSection({
  copy,
  detailSections,
  fullHeight,
  hasInlineDiff,
  hasInputSection,
  hasResult,
  hasSearchHits,
  isPending,
  maxRenderChars,
  renderDetailAsCode,
  showDetail,
  showPayload,
  view
}: {
  copy: ToolStatusCopy
  detailSections: { body: string; summary: string }
  fullHeight: boolean
  hasInlineDiff: boolean
  hasInputSection: boolean
  hasResult: boolean
  hasSearchHits: boolean
  isPending: boolean
  maxRenderChars?: number
  renderDetailAsCode: boolean
  showDetail: boolean
  showPayload: boolean
  view: ToolView
}) {
  if (showPayload) {
    return null
  }

  if (showDetail) {
    const showHeading = hasInputSection && hasResult && view.status !== 'error' && !view.detailLabel

    return (
      <div className="min-w-0">
        {showHeading && <p className={TOOL_SECTION_LABEL_CLASS}>{copy.outputLabel}</p>}
        <ToolDetailBody
          detailSections={detailSections}
          fullHeight={fullHeight}
          maxRenderChars={maxRenderChars}
          renderDetailAsCode={renderDetailAsCode}
          view={view}
        />
      </div>
    )
  }

  if (hasInputSection && hasResult && !isPending && !hasInlineDiff && !hasSearchHits && !view.imageUrl) {
    return (
      <p className="m-0 text-[length:calc(0.7rem*var(--conversation-meta-scale,1))] italic text-(--ui-text-tertiary)">
        {copy.noOutput}
      </p>
    )
  }

  return null
}

/** The expanded body of one tool row: preview, diff, search hits, stdout/stderr, raw payload. */
function ToolEntryBody({
  copy,
  copyAction,
  detailSections,
  hasSearchHits,
  inputEntries,
  isFileEdit,
  isPending,
  isTruncatedPreview,
  maxRenderChars,
  onShowAll,
  part,
  previewBytes,
  previewError,
  previewLoading,
  renderDetailAsCode,
  searchResultsLabel,
  showDetail,
  showInlineDiff,
  showPayload,
  toolViewMode,
  view
}: ToolEntryBodyProps) {
  const hasCopyableOutput = typeof copyAction.text === 'function' || Boolean(copyAction.text)
  const hasInputSection = inputEntries.length > 0 && !showPayload

  return (
    <div
      className="relative grid grid-cols-1 w-full min-w-0 max-w-full gap-1.5 overflow-hidden p-1.5"
      data-slot="tool-entry-body"
    >
      {hasCopyableOutput && (
        <CopyButton
          appearance="inline"
          className="absolute right-4 top-1.5 z-10 h-5 gap-0 rounded-md px-1 opacity-5 transition-opacity group-hover/tool-block:opacity-100 hover:opacity-100 focus-visible:opacity-100"
          iconClassName="size-3"
          label={copyAction.label}
          showLabel={false}
          side="left"
          stopPropagation
          text={copyAction.text}
        />
      )}
      {part.toolName === 'terminal' && toolViewMode !== 'technical' && (
        <TerminalTranscript command={view.terminalCommand} exitCode={view.terminalExitCode} />
      )}
      {hasInputSection && <ToolInputSection copy={copy} entries={inputEntries} maxRenderChars={maxRenderChars} />}
      {view.imageUrl && (
        <div className="max-w-72 overflow-hidden rounded-[0.25rem] border border-(--ui-stroke-tertiary)">
          <MarkdownImage alt={copy.outputAlt} src={view.imageUrl} />
        </div>
      )}
      {hasSearchHits && view.searchHits && (
        <div className="max-w-full text-[length:calc(0.75rem*var(--conversation-meta-scale,1))] leading-relaxed text-(--ui-text-secondary)">
          {view.searchQuery && (
            <p className="mb-1 flex min-w-0 gap-1.5 wrap-anywhere">
              <span className="shrink-0 font-medium text-(--ui-text-tertiary)">Search</span>
              <span>{view.searchQuery}</span>
            </p>
          )}
          {searchResultsLabel && <p className={TOOL_SECTION_LABEL_CLASS}>{searchResultsLabel}</p>}
          <SearchResultsList hits={view.searchHits} />
        </div>
      )}
      {showInlineDiff && (
        <FileDiffPanel className="-mt-1.5" diff={view.inlineDiff} path={isFileEdit ? view.subtitle : undefined} />
      )}
      <ToolOutputSection
        copy={copy}
        detailSections={detailSections}
        fullHeight={part.toolName === 'cronjob'}
        hasInlineDiff={showInlineDiff}
        hasInputSection={hasInputSection}
        hasResult={part.result !== undefined}
        hasSearchHits={hasSearchHits}
        isPending={isPending}
        maxRenderChars={maxRenderChars}
        renderDetailAsCode={renderDetailAsCode}
        showDetail={showDetail}
        showPayload={showPayload}
        view={view}
      />
      {showPayload && <ToolPayloadDisclosure args={part.args} maxChars={maxRenderChars} result={part.result} />}
      {isTruncatedPreview && (
        <ToolOutputPreviewBar
          bytes={previewBytes}
          copy={copy}
          error={previewError}
          loading={previewLoading}
          onShowAll={onShowAll}
        />
      )}
    </div>
  )
}

interface TerminalTranscriptProps {
  command?: string
  exitCode?: number
}

function TerminalTranscript({ command, exitCode }: TerminalTranscriptProps) {
  if (!command && exitCode === undefined) {
    return null
  }

  return (
    <div className="flex min-w-0 items-center gap-2 rounded-[0.25rem] border border-(--ui-stroke-tertiary) bg-(--ui-bg-quinary) px-2 py-1.5 font-mono text-[length:calc(0.7rem*var(--conversation-meta-scale,1))] leading-relaxed">
      {command && (
        <code className="min-w-0 flex-1 whitespace-pre-wrap wrap-anywhere text-(--ui-text-secondary)">
          <span aria-hidden className="select-none text-(--ui-accent-secondary)">
            ${' '}
          </span>
          {command}
        </code>
      )}
      {exitCode !== undefined && (
        <span
          className={cn(
            'shrink-0 rounded bg-(--ui-bg-tertiary) px-1 py-px text-[length:calc(0.6rem*var(--conversation-meta-scale,1))] tabular-nums',
            exitCode === 0 ? 'text-ds-success' : 'text-ds-warning'
          )}
        >
          exit {exitCode}
        </span>
      )}
    </div>
  )
}

// Tools that draw their own surface and must never be folded into a run's
// summary live in `fallback-model` (`isCardTool`) — the DOM render budget
// prices a turn by the same rule, so both sides have to agree on which rows
// collapse into a summary line and which mount their own markup.

export type RunItem = { end: number; kind: 'run'; start: number } | { index: number; kind: 'card' }

/**
 * Split a range of parts into cards and the runs of activity between them.
 *
 * Order is preserved rather than sorted into "all the runs, then all the
 * cards": a turn that reads, edits, then reads again shows a summary, the
 * diff, then a second summary, in the sequence it happened. Indices are
 * relative to the range. An empty name is a part that isn't a tool call at
 * all, which passes through as its own card.
 */
export function splitRunItems(toolNames: readonly string[]): RunItem[] {
  const items: RunItem[] = []
  let run: null | Extract<RunItem, { kind: 'run' }> = null

  toolNames.forEach((name, index) => {
    if (!name || isCardTool(name)) {
      run = null
      items.push({ index, kind: 'card' })

      return
    }

    if (run) {
      run.end = index
    } else {
      run = { end: index, kind: 'run', start: index }
      items.push(run)
    }
  })

  return items
}

/**
 * The live run, as one line.
 *
 * A run in progress shows only what it is doing right now; each new action
 * slides the one before it up and out of a single-line window, so a turn that
 * touches thirty files reads as one line ticking over in place instead of a
 * list growing down the page. When the run settles the ticker goes away and
 * the summary above it is all that's left.
 */
// The one grey line that stands in for a run of tool calls — "Explored 3
// files, ran 5 commands". Live, it narrates in the present tense above the
// ticker by default; its toggle can reveal the activity before it settles.
function ToolRunHeader({
  completedAt,
  count,
  instant,
  live,
  onToggle,
  open,
  startedAt,
  summary,
  toggleRef,
  userDevice
}: {
  completedAt?: number
  count: number
  instant: boolean
  live: boolean
  onToggle?: () => void
  open: boolean
  startedAt?: number
  summary: string
  toggleRef?: RefObject<HTMLButtonElement | null>
  /** A call in the run acted on the user's computer: the collapsed line says so too. */
  userDevice: boolean
}) {
  const portal = usePortalShell()

  if (portal) {
    return (
      <div className="min-w-0" data-conversation-scaffold="" data-tool-summary="">
        <button
          aria-expanded={onToggle ? open : undefined}
          className="tool-summary-btn"
          data-slot="disclosure-row-toggle"
          disabled={!onToggle}
          onClick={onToggle}
          ref={toggleRef}
          type="button"
        >
          <span aria-hidden className="tool-summary-icon">
            {!live ? (
              <Codicon name="check" size="1rem" />
            ) : open ? (
              // Open, the running child row beside this header owns the one
              // animated spinner (HADESK-597); the header rests.
              <Codicon name="sync" size="1rem" />
            ) : (
              // Collapsed, those child rows are hidden, so the header keeps the
              // live motion cue.
              <GlyphSpinner />
            )}
          </span>
          <FadeText className="tool-summary-title">
            <DrawerSummary instant={instant} text={summary} />
          </FadeText>
          {userDevice && <UserDeviceMark />}
          <span className="tool-summary-count">{count} steps</span>
          <span className="tool-summary-duration">
            <TimelineTimestamp completedAt={completedAt} timestamp={startedAt} />
          </span>
          {onToggle && (
            <Codicon
              aria-hidden
              className={cn('tool-summary-chevron', open && 'rotate-180')}
              name="chevron-down"
              size="1rem"
              style={{
                transitionDuration: instant ? '0ms' : `${TOOL_DRAWER_HEIGHT_MS}ms`,
                transitionTimingFunction: instant ? 'linear' : TOOL_DRAWER_HEIGHT_EASE
              }}
            />
          )}
        </button>
      </div>
    )
  }

  return (
    <div className="min-w-0" data-conversation-scaffold="" data-tool-summary="">
      <ScaffoldRow
        caretDurationMs={TOOL_DRAWER_HEIGHT_MS}
        caretEase={TOOL_DRAWER_HEIGHT_EASE}
        instantMotion={instant}
        onToggle={onToggle}
        open={open}
        toggleRef={toggleRef}
        trailing={<TimelineTimestamp completedAt={completedAt} timestamp={startedAt} />}
      >
        <FadeText className={cn(SCAFFOLD_LABEL_CLASS, 'truncate')}>
          <DrawerSummary instant={instant} text={summary} />
        </FadeText>
        {userDevice && <UserDeviceMark />}
      </ScaffoldRow>
    </div>
  )
}

const EMPTY_IDS: readonly string[] = []

interface ToolRunState {
  approvalActivity: boolean
  completedAt?: number
  count: number
  /** Disclosure id of each row in the run, so the run can tell when one is open. */
  entryIds: readonly string[]
  hasError: boolean
  hasHiddenRunning: boolean
  inlineDiffIds: readonly string[]
  key: string
  live: boolean
  silentFlags: readonly boolean[]
  startedAt?: number
  summary: string
  userDevice: boolean
}

function toolRunTrailMeta(tools: readonly ToolPart[], entryIds: readonly string[]) {
  const silentFlags = tools.map(tool => isSilentTool(tool.toolName) && !tool.isError)
  const visibleRunningIndices: number[] = []
  let visibleCount = 0

  for (let index = 0; index < tools.length; index++) {
    if (silentFlags[index]) {
      continue
    }

    if (tools[index].result === undefined) {
      visibleRunningIndices.push(visibleCount)
    }

    visibleCount += 1
  }

  const cutoff = Math.max(0, visibleCount - 1)
  const hasError = tools.some(failedCallNeedsUser)
  const hasHiddenRunning = visibleRunningIndices.some(visibleIndex => visibleIndex < cutoff)
  const inlineDiffIds = tools.flatMap((tool, index) =>
    inlineDiffFromResult(toolResultRecord(tool)) ? [entryIds[index]] : []
  )

  return { hasError, hasHiddenRunning, inlineDiffIds, silentFlags }
}

// assistant-ui compares selector results with `Object.is` and calls the
// selector on every store update, so returning a fresh object here would
// re-render the group on every text delta in the turn. The run only changes
// when a call arrives or one finishes; cache on exactly that.
function useToolRun(startIndex: number, endIndex: number): ToolRunState {
  const { locale } = useI18n()
  const cache = useRef<null | { signature: string; tools: readonly ToolPart[]; value: ToolRunState }>(null)

  return useAuiState(state => {
    const parts = state.message.parts
    const tools = parts.slice(Math.max(0, startIndex), endIndex + 1).filter(isToolCallPart)
    const timelineTools = tools as unknown as ToolPart[]

    // Live means the turn is still working and nothing has come after this run
    // — not that some call is unresolved. Those differ in the gap between one
    // call finishing and the next arriving, which for sequential calls is most
    // of the run: it fell back to past tense there, unmounting the ticker and
    // dropping its reel to the top instead of scrolling.
    //
    // The tail bound is what keeps this honest — a turn that ends, or an agent
    // that moves on to later parts, leaves the run settled and collapsible.
    const live = selectMessageRunning(state) && endIndex >= parts.length - 1

    const signature = timelineTools
      .map(
        tool =>
          `${tool.toolCallId}:${tool.result === undefined ? 0 : 1}:${tool.timestamp ?? ''}:${tool.completedAt ?? ''}`
      )
      .concat(String(live), state.message.id, locale)
      .join('|')

    // The arguments may arrive after tool.start. Compare references rather
    // than stringify potentially huge args/results on every streaming tick.
    const sameInputs =
      cache.current?.tools.length === timelineTools.length &&
      timelineTools.every((tool, index) => {
        const previous = cache.current!.tools[index]

        return (
          tool.args === previous.args &&
          tool.result === previous.result &&
          tool.toolName === previous.toolName &&
          tool.isError === previous.isError
        )
      })

    if (cache.current?.signature !== signature || !sameInputs) {
      const entryIds = tools.map(tool => toolEntryDisclosureId(state.message.id, tool))
      const { hasError, hasHiddenRunning, inlineDiffIds, silentFlags } = toolRunTrailMeta(timelineTools, entryIds)

      cache.current = {
        signature,
        tools: timelineTools,
        value: {
          completedAt: timelineTools.reduce<number | undefined>(
            (latest, tool) =>
              tool.completedAt === undefined
                ? latest
                : latest === undefined
                  ? tool.completedAt
                  : Math.max(latest, tool.completedAt),
            undefined
          ),
          count: tools.length,
          approvalActivity: tools.length > 0 && tools.every(isApprovalActivity),
          entryIds,
          hasError,
          hasHiddenRunning,
          inlineDiffIds,
          key: `${state.message.id}:${tools[0]?.toolCallId ?? ''}`,
          live,
          silentFlags,
          startedAt: timelineTools.reduce<number | undefined>(
            (earliest, tool) =>
              tool.timestamp === undefined
                ? earliest
                : earliest === undefined
                  ? tool.timestamp
                  : Math.min(earliest, tool.timestamp),
            undefined
          ),
          summary: summarizeToolRun(tools, live),
          userDevice: tools.some(ranOnUserDevice)
        }
      }
    }

    return cache.current.value
  })
}

function selectTurnRunning(state: {
  message: { id: string; status?: { type?: string } }
  thread: { isRunning?: boolean; messages: readonly { id: string; role: string; status?: { type?: string } }[] }
}): boolean {
  if (state.message.status?.type === 'running') {
    return true
  }

  if (!isCurrentTurnMessage(state.thread.messages, state.message.id)) {
    return false
  }

  if (state.thread.isRunning) {
    return true
  }

  return state.thread.messages.some(
    message => message.status?.type === 'running' && isCurrentTurnMessage(state.thread.messages, message.id)
  )
}

/**
 * One run of consecutive activity calls, headed by the line that summarizes it.
 *
 * The run is identified by its FIRST tool call, never by its position: a live
 * stream and the same turn rehydrated from history agree on which calls belong
 * together, but not on the indices they land at, because rehydration folds a
 * turn into one bubble that the live view spreads over several. Keying off the
 * index is what made an earlier attempt at this reshuffle the moment a turn
 * settled. `lib/tool-run-continuity.test.ts` locks that agreement down.
 *
 * Live, the run is a summary plus the one-line ticker. Settled, the summary is
 * the whole of it until the user opens it. `ToolEmbedContext` is false so each
 * row still owns its own chrome (timer / copy) when shown.
 */
const ToolRun: FC<PropsWithChildren<{ endIndex: number; startIndex: number }>> = ({
  children,
  endIndex,
  startIndex
}) => {
  const messageRunning = useAuiState(selectMessageRunning)
  const turnRunning = useAuiState(selectTurnRunning)
  const hideCodeDiffs = useStore($hideCodeDiffs)

  const {
    approvalActivity,
    completedAt,
    count,
    entryIds,
    hasError,
    hasHiddenRunning,
    inlineDiffIds,
    key,
    live,
    silentFlags,
    startedAt,
    summary,
    userDevice
  } = useToolRun(startIndex, endIndex)

  const sessionId = useStore(useSessionView().$runtimeId)
  // Only a command approval stands in for the turn's terminal rows; a folder
  // or site card leaves them as they are.
  const approval = useStore(useMemo(() => sessionCommandApprovalPending(sessionId), [sessionId]))
  const currentTurn = useAuiState(state => isCurrentTurnMessage(state.thread.messages, state.message.id))
  // A finished record shown outside a chat is never the active chat's turn, whatever that chat awaits.
  const recordView = useContext(ToolRecordViewContext)
  const disclosureId = `tool-run:${key}`
  const persistedOpen = useStore($toolDisclosureOpen(disclosureId))
  const defaultOpenIds = hideCodeDiffs ? EMPTY_IDS : inlineDiffIds
  const rowOpen = useStore(useMemo(() => $anyToolDisclosureOpen(entryIds, defaultOpenIds), [defaultOpenIds, entryIds]))
  const enterRef = useEnterAnimation(messageRunning, `tool-run:${key}`)
  const representedByApproval = !recordView && approval && currentTurn && approvalActivity
  // A chat's work log is one row per call, live and settled; the finished turn
  // folds as a whole (`thread/turn-work-fold.tsx`). Only a record outside a chat
  // still sums a run into one line.
  const summarized = recordView
  const expanded = !summarized || count < 2 || (persistedOpen ?? rowOpen)
  const collapsed = representedByApproval && !rowOpen && !persistedOpen
  // Keep the scrolling-row reel eligible across the whole running turn until
  // TurnWorkFold takes over. Separate eligibility from user expansion so the
  // disclosure button stays mounted (preserving focus) and can toggle both ways.
  const reelEligible =
    turnRunning && !summarized && count > 1 && !rowOpen && !representedByApproval && !hasHiddenRunning && !hasError
  const trailExpanded = Boolean(persistedOpen)
  const reduced = useReducedMotion()

  // The original runtime stays mounted while its summary owns the activity.
  // Reveal its footprint gradually when the last approval clears, instead of
  // inserting all represented rows in the outgoing card's first exit frame.
  return (
    <ToolRunDisclosureContext.Provider value={disclosureId}>
      <ToolRunFrame
        collapsed={collapsed}
        completedAt={completedAt}
        count={count}
        enterRef={enterRef}
        expanded={expanded}
        live={live}
        onToggle={() => setToolDisclosureOpen(disclosureId, !expanded)}
        onToggleTrail={() => setToolDisclosureOpen(disclosureId, !trailExpanded)}
        reduced={Boolean(reduced)}
        reelEligible={reelEligible}
        representedByApproval={Boolean(representedByApproval)}
        shouldAnimateIn={Boolean(currentTurn && approvalActivity && messageRunning && !reduced)}
        silentFlags={silentFlags}
        startedAt={startedAt}
        summarized={summarized}
        summary={summary}
        trailExpanded={trailExpanded}
        userDevice={userDevice}
      >
        {children}
      </ToolRunFrame>
    </ToolRunDisclosureContext.Provider>
  )
}

function ToolRunFrame({
  children,
  collapsed,
  completedAt,
  count,
  enterRef,
  expanded,
  live,
  onToggle,
  onToggleTrail,
  reduced,
  reelEligible,
  representedByApproval,
  shouldAnimateIn,
  silentFlags,
  startedAt,
  summarized,
  summary,
  trailExpanded,
  userDevice
}: PropsWithChildren<{
  collapsed: boolean
  completedAt?: number
  count: number
  enterRef: EnterAnimationRef
  expanded: boolean
  live: boolean
  onToggle: () => void
  onToggleTrail: () => void
  reduced: boolean
  reelEligible: boolean
  representedByApproval: boolean
  shouldAnimateIn: boolean
  silentFlags: readonly boolean[]
  startedAt?: number
  summarized: boolean
  summary: string
  trailExpanded: boolean
  userDevice: boolean
}>) {
  const instant = useDrawerMotionInstant()
  const toggleRef = useRef<HTMLButtonElement>(null)

  return (
    <motion.div
      animate={{ height: collapsed ? 0 : 'auto' }}
      aria-hidden={collapsed || undefined}
      // `grid-cols-1` pins `minmax(0, 1fr)` so nowrap summaries and `overflow: clip` tickers cannot blow out an implicit `auto` track.
      className="grid grid-cols-1 min-w-0 max-w-full gap-(--tool-row-gap) overflow-hidden"
      data-slot="tool-block"
      data-tool-count={count}
      data-tool-group=""
      data-tool-group-open={expanded ? '' : undefined}
      data-tool-summarized={summarized ? '' : undefined}
      inert={collapsed}
      initial={shouldAnimateIn ? { height: 0 } : false}
      ref={enterRef}
      transition={{ duration: reduced ? 0 : 0.22, ease: 'easeInOut' }}
    >
      {summarized && count > 1 && !representedByApproval && (
        <ToolRunHeader
          completedAt={completedAt}
          count={count}
          instant={instant}
          live={live}
          onToggle={onToggle}
          open={expanded}
          startedAt={startedAt}
          summary={summary}
          toggleRef={toggleRef}
          userDevice={userDevice}
        />
      )}
      <ToolDrawerBody focusRef={toggleRef} open={expanded}>
        <ToolRunTrail
          active={reelEligible}
          expanded={trailExpanded}
          instant={instant}
          onToggleExpand={onToggleTrail}
          silentFlags={silentFlags}
          summarized={summarized}
        >
          {children}
        </ToolRunTrail>
      </ToolDrawerBody>
    </motion.div>
  )
}

// The name the run splitter classifies a part by: connector and MCP calls are cards, and so is set_theme
// reached through the tool_call bridge (a reloaded transcript). Keep only the visibility bit,
// not the receipt text, in the selector key.
const KEEP_KEY_SUFFIX = '\u0001keep'

function toolGroupKey(part: {
  args: ToolCallMessagePartProps['args']
  result?: ToolCallMessagePartProps['result']
  toolName: string
}): string {
  const { args, result, toolName } = part
  const card =
    connectorCalls(toolName, args).length || mcpTargets(toolName, args).length
      ? CONNECTION_CARD_KEY
      : setThemeCall(toolName, args)
        ? SET_THEME_TOOL
        : toolName

  return keepsWhenWorkFolded({ result, toolName: card }) ? `${card}${KEEP_KEY_SUFFIX}` : card
}

function toolGroupPart(key: string): { keep: boolean; toolName: string } {
  const keep = key.endsWith(KEEP_KEY_SUFFIX)

  return { keep, toolName: keep ? key.slice(0, -KEEP_KEY_SUFFIX.length) : key }
}

/**
 * A range of consecutive tool calls, split into the cards that must stay on
 * screen and the runs of activity between them.
 *
 * assistant-ui hands the whole adjacent range over as one group; what belongs
 * together is a narrower question than adjacency. A diff or a question for the
 * user is the point of the turn and renders in place, while the reads and
 * commands around it collapse into a line. Splitting here rather than asking
 * for different ranges keeps the decision next to the rendering that depends
 * on it.
 */
export const ToolGroupSlot: FC<PropsWithChildren<{ endIndex: number; startIndex: number }>> = ({
  children,
  endIndex,
  startIndex
}) => {
  const showToolActivity = useStore($showToolActivity)
  const recordView = useContext(ToolRecordViewContext)

  // Joined rather than returned as an array: assistant-ui compares selector
  // results with `Object.is` and re-runs them on every store update, so a
  // fresh array would re-render the whole group on every text delta.
  const toolNameKey = useAuiState(state =>
    state.message.parts
      .slice(Math.max(0, startIndex), endIndex + 1)
      .map(part => (part.type === 'tool-call' ? toolGroupKey(part) : ''))
      .join('\u0000')
  )
  const partKeys = useMemo(() => toolNameKey.split('\u0000').map(toolGroupPart), [toolNameKey])

  const items = useMemo(() => {
    const names = partKeys.map(part => part.toolName)

    return recordView ? [{ end: names.length - 1, kind: 'run', start: 0 } as const] : splitRunItems(names)
  }, [recordView, partKeys])
  const rows = Children.toArray(children)
  const messageId = useAuiState(state => state.message.id)
  const fold = useContext(TurnWorkFoldContext)

  // The run scaffold ("Explored N files") is part of the tool feed and follows
  // display.tool_progress. Children still mount so clarify, diffs, and failed
  // calls can render on their own.
  if (!showToolActivity) {
    return children
  }

  return (
    <ToolEmbedContext.Provider value={false}>
      {items.map(item => {
        const [start, end] = item.kind === 'card' ? [item.index, item.index] : [item.start, item.end]

        // A finished run of work is one line where it began; only what the user
        // asked for or decided on (an image, a consent card) stays out of it.
        const drawn = rows
          .slice(start, end + 1)
          .filter(
            (_, index) => partKeys[start + index]?.keep || !partFolded(fold, messageId, startIndex + start + index)
          )

        return (
          <Fragment key={`${item.kind}:${start}`}>
            {workLineAt(fold, messageId, startIndex + start, startIndex + end)}
            {item.kind === 'card' || !drawn.length ? (
              drawn
            ) : (
              <ToolRun endIndex={startIndex + end} startIndex={startIndex + start}>
                {drawn}
              </ToolRun>
            )}
          </Fragment>
        )
      })}
    </ToolEmbedContext.Provider>
  )
}

/**
 * Per-tool fallback. Now strictly returns a single ToolEntry — the
 * grouping decision lives in ToolGroupSlot above, so this never swaps
 * its return type and the underlying ToolEntry stays mounted across
 * group-shape changes.
 */
type TimelineToolCallProps = ToolCallMessagePartProps &
  Pick<
    ToolPart,
    | 'completedAt'
    | 'innerToolName'
    | 'interrupted'
    | 'labelPreview'
    | 'resultBytes'
    | 'resultChars'
    | 'resultRowId'
    | 'resultTruncated'
    | 'timestamp'
    | 'toolResultMetadata'
  >

export const ToolFallback = ({
  toolCallId,
  toolName,
  args,
  completedAt,
  innerToolName,
  interrupted,
  isError,
  labelPreview,
  result,
  resultBytes,
  resultChars,
  resultRowId,
  resultTruncated,
  toolResultMetadata,
  timestamp
}: TimelineToolCallProps) => {
  const part: ToolPart = {
    args,
    completedAt,
    innerToolName,
    interrupted,
    isError,
    labelPreview,
    result,
    resultBytes,
    resultChars,
    resultRowId,
    resultTruncated,
    toolResultMetadata,
    timestamp,
    toolCallId,
    toolName,
    type: 'tool-call'
  }

  return <ToolEntry part={part} />
}
