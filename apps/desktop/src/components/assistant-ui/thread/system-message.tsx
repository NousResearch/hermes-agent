import { MessagePrimitive, useAuiState } from '@assistant-ui/react'
import type { ReplySegment, ReplyStyle } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { type FC, Fragment, type ReactNode, use, useCallback, useRef, useState } from 'react'

import { requestComposerInsert } from '@/app/chat/composer/focus'
import { useComposerScope } from '@/app/chat/composer/scope'
import { useSessionView } from '@/app/chat/session-view'
import { failedTurnRetryAllowed } from '@/app/session/hooks/use-prompt-actions/utils'
import { DirectiveContent } from '@/components/assistant-ui/directive-content'
import { MarkdownTextContent } from '@/components/assistant-ui/markdown-text'
import { messageAttachmentRefs, messageContentText } from '@/components/assistant-ui/thread/content'
import { PluginCardRow, useClaimedPluginCard } from '@/components/assistant-ui/thread/plugin-card'
import { ReviewNote } from '@/components/assistant-ui/thread/review-note'
import { ScheduledReport } from '@/components/assistant-ui/thread/scheduled-report'
import { MessageTimelineTimestamp } from '@/components/assistant-ui/thread/timeline-timestamp'
import { useTranscriptWindow } from '@/components/assistant-ui/thread/transcript-window'
import { UserMessageText } from '@/components/assistant-ui/thread/user-message-text'
import { FoldToggleContext } from '@/components/assistant-ui/thread/work-fold-anchor'
import { ExpandableBlock } from '@/components/chat/expandable-block'
import { SCAFFOLD_GLYPH_CLASS, SCAFFOLD_LABEL_CLASS, ScaffoldRow } from '@/components/chat/scaffold-row'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { CopyButton } from '@/components/ui/copy-button'
import { LogView } from '@/components/ui/log-view'
import { ToolIcon } from '@/components/ui/tool-icon'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import type { FailedTurnRetry } from '@/lib/chat-messages'
import type { ScheduledReportContent } from '@/lib/chat-messages/scheduled-report'
import { ExternalLink, LinkifiedText } from '@/lib/external-link'
import { triggerHaptic } from '@/lib/haptics'
import { cn } from '@/lib/utils'
import { $cronRunReadOnlyVerdicts, $readOnlyStoredTranscripts, isReadOnlyRuntimeId } from '@/store/read-only-transcript'
import { isWatchWindow } from '@/store/windows'

const SLASH_STATUS_RE = /^slash:(?<command>\/[^\n]+)\n(?<output>[\s\S]*)$/
const STEER_NOTE_RE = /^steer:(?<text>[\s\S]+)$/
// The label ends at a colon — the backend's English summary uses an ASCII one,
// but a localized summary may use its script's own (zh "自我改进回顾：…"). Accept
// both, or the whole line reads as the label.
const REVIEW_NOTE_RE = /^review:(?<label>[^:\n：]+)[：:]?\s*(?<detail>[\s\S]*)$/
// A usage-window plan gauge exactly as the backend renders it: `[` + 10 cells of
// `|` then spaces + `]`. Only a window plan's /usage output carries one.
const USAGE_WINDOW_GAUGE_RE = /\[(?=[| ]{10}\])\|* *\]/

interface BackgroundResultProps {
  text: string
  report: string
  process?: boolean
  /** Render the report verbatim (tool output) even without the process glyph. */
  literal?: boolean
  scheduled?: ScheduledReportContent
}

export const BackgroundResult: FC<BackgroundResultProps> = ({ text, report, process, literal, scheduled }) => {
  const [open, setOpen] = useState(false)

  if (scheduled && !process) {
    return (
      <div className="flex w-full min-w-0 flex-col pb-(--conversation-turn-gap)">
        <ScheduledReport {...scheduled} standalone={false} />
        <details className="mt-1.5 min-w-0 pl-(--message-text-indent)">
          <summary className={cn(SCAFFOLD_LABEL_CLASS, 'cursor-pointer select-none')}>{text}</summary>
          <LogView className="mt-1.5">{scheduled.diagnostics}</LogView>
        </details>
      </div>
    )
  }
  return (
    <div
      className="flex w-full min-w-0 flex-col self-start py-1 pl-(--message-text-indent)"
      data-slot="aui_background-result"
    >
      <div data-conversation-scaffold="">
        <ScaffoldRow
          onToggle={report ? () => setOpen(!open) : undefined}
          open={open}
          trailing={
            <>
              {' '}
              <MessageTimelineTimestamp />
            </>
          }
        >
          {process && (
            <span className={SCAFFOLD_GLYPH_CLASS}>
              <ToolIcon className="text-(--ui-text-tertiary)" name="terminal" size="0.875rem" />
            </span>
          )}
          <span className={cn(SCAFFOLD_LABEL_CLASS, 'min-w-0 truncate')}>{text}</span>
        </ScaffoldRow>
      </div>
      {open &&
        (process || literal ? (
          // A cron/background report is only on screen because the reader opened
          // it, so it renders at its natural height. A capped inner scroller here
          // trapped long job output in a box the reader could not expand
          // (HADESK-575); collapsing the row is the way back.
          <LogView className="mt-2" data-slot="aui_background-report">
            {report}
          </LogView>
        ) : (
          <div className="mt-2 min-w-0 max-w-full wrap-anywhere" data-slot="aui_background-report">
            <MarkdownTextContent isRunning={false} text={report} />
          </div>
        ))}
    </div>
  )
}

/** True where nothing can be sent from this transcript: a history page, a watch window, a stored-transcript tile. */
function useReadOnlyTranscript(): boolean {
  const { isHistorical } = useTranscriptWindow()
  const view = useSessionView()
  const storedId = useStore(view.$storedId)
  const runtimeId = useStore(view.$runtimeId)
  const readOnlyTranscripts = useStore($readOnlyStoredTranscripts)
  // Subscribe to the verdict map: a cron run can resolve after the tile opened,
  // and a read-only verdict must remove the offered button without a remount.
  const cronVerdicts = useStore($cronRunReadOnlyVerdicts)
  const threadDisabled = useAuiState(s => s.thread.isDisabled)

  return (
    isHistorical ||
    isWatchWindow() ||
    threadDisabled ||
    isReadOnlyRuntimeId(runtimeId) ||
    Boolean(storedId && (readOnlyTranscripts.has(storedId.trim()) || cronVerdicts.get(storedId.trim()) === true))
  )
}

/** A safety-refused turn kept for display: the user's own message, greyed, with a short notice that the
 *  model's safety filter refused it. Right-aligned like the prompt it was, but a dashed muted card: never
 *  the blue user bubble, never a reply. Edit puts the text back in the composer instead of opening an
 *  editor here: the refused turn is not in the model's history, so there is nothing to rewind, and the
 *  text goes out again as one new message. */
const ContentRefusedNote: FC<{ attachmentRefs: readonly string[]; notice: string; userText: string }> = ({
  attachmentRefs,
  notice,
  userText
}) => {
  const copy = useI18n().t.assistant.thread
  const { target } = useComposerScope()
  const readOnly = useReadOnlyTranscript()

  return (
    <MessagePrimitive.Root
      className="flex w-full min-w-0 max-w-full flex-col items-stretch gap-1 self-end pb-(--conversation-turn-gap)"
      data-role="system"
      data-slot="aui_content-refused"
    >
      <div className="ml-auto flex min-w-0 max-w-full flex-col gap-1.5 rounded-xl border border-dashed border-(--ui-stroke-tertiary) px-3 py-2 text-left opacity-70">
        {userText && (
          <div data-selectable-text="true">
            <UserMessageText className="wrap-anywhere text-(--ui-text-tertiary)" text={userText} />
          </div>
        )}
        {attachmentRefs.length > 0 && (
          <div className="flex flex-wrap gap-1">
            <DirectiveContent text={attachmentRefs.join(' ')} />
          </div>
        )}
        <span className="flex items-center gap-1.5 text-[0.6875rem] leading-5 text-muted-foreground/70">
          <Codicon className="shrink-0 text-muted-foreground/60" name="shield" size="0.75rem" />
          <span className="wrap-anywhere">{notice}</span>
        </span>
      </div>
      <div className="flex items-center justify-end gap-1">
        <MessageTimelineTimestamp className="pr-1.5" />
        {userText && <CopyButton appearance="icon" text={userText} />}
        {userText && !readOnly && (
          <Tip label={copy.editMessage}>
            <Button
              aria-label={copy.editMessage}
              onClick={() => {
                triggerHaptic('selection')
                requestComposerInsert(userText, { target })
              }}
              size="icon"
              type="button"
              variant="ghost"
            >
              <Codicon name="edit" />
            </Button>
          </Tip>
        )}
      </div>
    </MessagePrimitive.Root>
  )
}

/**
 * The failed-turn notice, with its own resend invitation rendered as the
 * inline action it describes. Only the latest failed turn in a writable chat
 * gets a button; an older notice, a history page, a watch window, or a
 * stored-transcript tile keeps the same sentence as plain text. The handler
 * reloads from this row's anchor, which re-admits the prompt and attachment
 * refs the failed turn closed — never the composer draft or a newer message.
 */
const FailedTurnRetryNotice: FC<{
  onRetryFailedTurn?: (parentId: string | null) => Promise<void> | void
  payload: FailedTurnRetry
}> = ({ onRetryFailedTurn, payload }) => {
  const { t } = useI18n()
  const copy = t.assistant.thread.failedTurnRetry
  const parentId = useAuiState(s => {
    const index = s.thread.messages.findIndex(message => message.id === s.message.id)

    return index > 0 ? s.thread.messages[index - 1].id : null
  })

  // Use the same verdict as the preceding card: a recovered rate limit no longer needs a resend.
  const newerUserTurn = useAuiState(s => {
    const index = s.thread.messages.findIndex(message => message.id === s.message.id)

    return (
      Boolean(s.thread.messages[index - 1]?.metadata?.custom?.resolvedError) ||
      (index >= 0 && s.thread.messages.slice(index + 1).some(message => message.role === 'user'))
    )
  })

  const running = useAuiState(s => s.thread.isRunning)
  const readOnly = useReadOnlyTranscript()
  const [retrying, setRetrying] = useState(false)
  const retryingRef = useRef(false)
  const hasPayload = Boolean(payload.prompt || payload.attachmentRefs?.length)
  const allowed = failedTurnRetryAllowed({ hasPayload, newerUserTurn, readOnly, retrying, running })
  const offer = Boolean(onRetryFailedTurn) && hasPayload && !readOnly && !newerUserTurn && !running

  const retry = useCallback(async () => {
    if (!onRetryFailedTurn || !allowed || retryingRef.current) {
      return
    }

    retryingRef.current = true
    setRetrying(true)
    triggerHaptic('submit')

    try {
      await onRetryFailedTurn(parentId)
    } finally {
      retryingRef.current = false
      setRetrying(false)
    }
  }, [allowed, onRetryFailedTurn, parentId])

  return (
    <MessagePrimitive.Root
      className="w-[60%] max-w-[44rem] self-center px-2 py-0.5 text-center text-[0.6875rem] leading-5 text-muted-foreground/55"
      data-role="system"
      data-slot="aui_system-message-root"
    >
      <span className="whitespace-pre-wrap">
        {copy.before}
        {offer ? (
          <Button
            className="text-[length:inherit] leading-5 align-baseline"
            data-testid="failed-turn-retry"
            disabled={!allowed}
            onClick={() => void retry()}
            size="inline"
            type="button"
            variant="textStrong"
          >
            {copy.action}
          </Button>
        ) : (
          copy.action
        )}
        {copy.after}
      </span>{' '}
      <MessageTimelineTimestamp className="ml-1.5" />
    </MessagePrimitive.Root>
  )
}

const SEGMENT_CLASS: Record<Exclude<ReplyStyle, 'link'>, string> = {
  code: 'font-mono text-[0.9em]',
  em: 'italic',
  strong: 'font-semibold'
}

/** A command's answer. Styled runs come from the gateway, which knows Hermes' own words from the user's;
 *  the text itself is never read for formatting or for links: a chat title may hold an address. */
const SlashOutput: FC<{ className: string; segments?: readonly ReplySegment[]; text: string }> = ({
  className,
  segments,
  text
}) => {
  if (!segments) {
    return <LinkifiedText className={className} explicitOnly pretty={false} text={text} />
  }

  return (
    <span className={className}>
      {segments.map(({ style, text: run }, index) => {
        if (style === 'link' && /^https?:\/\//.test(run)) {
          return (
            <ExternalLink href={run} key={index}>
              {run}
            </ExternalLink>
          )
        }

        if (!style || style === 'link') {
          return <Fragment key={index}>{run}</Fragment>
        }

        const Tag = style

        return (
          <Tag className={SEGMENT_CLASS[style]} key={index}>
            {run}
          </Tag>
        )
      })}
    </span>
  )
}

/** A command's multi-line answer. It is open while it is the newest thing the user did, and folds to
 *  the same short preview as a long code block once they send their next message. */
const LongSlashOutput: FC<{ children: ReactNode }> = ({ children }) => {
  const movedOn = useAuiState(s => {
    const index = s.thread.messages.findIndex(message => message.id === s.message.id)

    return index >= 0 && s.thread.messages.slice(index + 1).some(message => message.role === 'user')
  })

  // Opened at the end of the chat it is read from its first line, so the view holds as for a "Worked for" line.
  const onFoldToggle = use(FoldToggleContext)
  const [opened, setOpened] = useState(false)

  const onToggle = (opening: boolean) => {
    onFoldToggle(opening)
    setOpened(opening)
  }

  return (
    <div data-opened={opened ? '' : undefined} data-slot="aui_command-output">
      <ExpandableBlock defaultExpanded={!movedOn} fadesContent onToggle={onToggle}>
        {children}
      </ExpandableBlock>
    </div>
  )
}

const SystemMessageBody: FC = () => {
  const { t } = useI18n()
  const text = useAuiState(s => messageContentText(s.message.content))
  const asyncResult = useAuiState(s => s.message.metadata.custom?.asyncResult)
  const resultKind = useAuiState(s => s.message.metadata.custom?.asyncResultKind)
  const processNotice = useAuiState(s => Boolean(s.message.metadata.custom?.processNotice))
  const processResult = resultKind === 'process' || processNotice
  const pluginCard = useClaimedPluginCard()
  const scheduledReport = useAuiState(s => s.message.metadata.custom?.scheduledReport) as
    | ScheduledReportContent
    | undefined

  const slashSegments = useAuiState(s => s.message.metadata.custom?.slashSegments) as ReplySegment[] | undefined

  const contentRefused = useAuiState(s => s.message.metadata.custom?.contentRefused as undefined | { notice?: string })
  const attachmentRefs = useAuiState(s => messageAttachmentRefs(s.message.metadata.custom?.attachmentRefs))

  // A safety-refused turn, kept for display only: the user's own message, greyed,
  // with a short notice. Not a user bubble, not a reply.
  if (contentRefused) {
    return (
      <ContentRefusedNote
        attachmentRefs={attachmentRefs}
        notice={contentRefused.notice ?? t.assistant.thread.contentRefusedNotice}
        userText={text}
      />
    )
  }

  if (!text) {
    return null
  }

  // A plugin's card whose Desktop half claims the directive renders as that
  // plugin's component; unclaimed, it falls through to the plain text row.
  if (pluginCard) {
    return <PluginCardRow card={pluginCard} />
  }

  if (processResult || (typeof asyncResult === 'string' && asyncResult)) {
    return (
      <MessagePrimitive.Root
        className="w-full min-w-0 self-start"
        data-role="system"
        data-slot="aui_system-message-root"
      >
        <BackgroundResult
          literal={resultKind === 'log'}
          process={processResult}
          report={typeof asyncResult === 'string' ? asyncResult : ''}
          scheduled={scheduledReport}
          text={text}
        />
      </MessagePrimitive.Root>
    )
  }

  // The self-improvement review saved something to memory/skills — the same
  // kind of event as a landed `memory` write, so it wears the same chrome:
  // brain glyph with the gold→purple glow, gradient label, purple detail,
  // left-aligned in the reading column like every other scaffold line.
  const reviewNote = text.match(REVIEW_NOTE_RE)

  if (reviewNote?.groups) {
    // A newly arriving review plays its one-shot entrance (HADESK-590); every
    // other mount renders the same row settled.
    return <ReviewNote detail={reviewNote.groups.detail.trim()} label={reviewNote.groups.label.trim()} />
  }

  const steerNote = text.match(STEER_NOTE_RE)

  if (steerNote?.groups) {
    return (
      <MessagePrimitive.Root
        className="flex max-w-[min(86%,44rem)] items-center gap-1.5 self-center px-2 py-0.5 text-[0.6875rem] leading-5 text-muted-foreground/60"
        data-role="system"
        data-slot="aui_system-message-root"
      >
        <Codicon className="text-muted-foreground/55" name="compass" size="0.75rem" />
        <span className="text-muted-foreground/55">steered</span>
        <span className="text-muted-foreground/35">·</span>
        <span className="whitespace-pre-wrap">{steerNote.groups.text.trim()}</span> <MessageTimelineTimestamp />
      </MessagePrimitive.Root>
    )
  }

  const slashStatus = text.match(SLASH_STATUS_RE)

  if (slashStatus?.groups) {
    const output = slashStatus.groups.output.trim()
    // Single-line status (e.g. "model → x") reads best centered inline; padded
    // multiline output (catalogs, usage tables) needs left-aligned, wider room
    // or the column alignment breaks.
    const multiline = output.includes('\n')
    // A window plan's /usage (token table + `[||||||    ]` plan gauges) only lines
    // up in a monospace face. Every other output keeps the default face.
    const tabular = multiline && USAGE_WINDOW_GAUGE_RE.test(output)

    return (
      <MessagePrimitive.Root
        className={cn(
          'w-[60%] max-w-[44rem] self-center px-2 py-0.5 text-[0.6875rem] leading-5 text-muted-foreground/60',
          multiline ? 'text-left' : 'text-center'
        )}
        data-role="system"
        data-slot="aui_system-message-root"
      >
        <span className="font-mono text-muted-foreground/55">{slashStatus.groups.command}</span>
        {multiline ? (
          <LongSlashOutput>
            <SlashOutput
              className={cn(
                'mt-0.5 block whitespace-pre-wrap',
                tabular &&
                  'font-mono text-[length:calc(0.65rem*var(--conversation-meta-scale,1))] leading-[calc(1.15rem*var(--conversation-meta-scale,1))]'
              )}
              segments={slashSegments}
              text={output}
            />
          </LongSlashOutput>
        ) : (
          <>
            <span className="mx-1.5 text-muted-foreground/35">·</span>
            <SlashOutput className="whitespace-pre-wrap" segments={slashSegments} text={output} />
          </>
        )}{' '}
        <MessageTimelineTimestamp className={cn(multiline ? 'mt-0.5 block' : 'ml-1.5')} />
      </MessagePrimitive.Root>
    )
  }

  const multiline = text.includes('\n')

  return (
    <MessagePrimitive.Root
      className={cn(
        'w-[60%] max-w-[44rem] self-center px-2 py-0.5 text-[0.6875rem] leading-5 text-muted-foreground/55',
        multiline ? 'text-left' : 'text-center'
      )}
      data-role="system"
      data-slot="aui_system-message-root"
    >
      <LinkifiedText className="whitespace-pre-wrap" explicitOnly pretty={false} text={text} />{' '}
      <MessageTimelineTimestamp className={cn(multiline ? 'mt-0.5 block' : 'ml-1.5')} />
    </MessagePrimitive.Root>
  )
}

/** System rows plus the failed-turn notice's inline retry. Split from the body
 *  so the notice's one extra branch stays out of that row dispatcher. */
export const SystemMessage: FC<{
  onRetryFailedTurn?: (parentId: string | null) => Promise<void> | void
}> = ({ onRetryFailedTurn }) => {
  const failedTurnRetry = useAuiState(s => s.message.metadata.custom?.failedTurnRetry as FailedTurnRetry | undefined)

  return failedTurnRetry ? (
    <FailedTurnRetryNotice onRetryFailedTurn={onRetryFailedTurn} payload={failedTurnRetry} />
  ) : (
    <SystemMessageBody />
  )
}
