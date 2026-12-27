import { ActionBarPrimitive, MessagePrimitive } from '@assistant-ui/react'

import { DirectiveContent } from '@/components/assistant-ui/directive-content'
import { MarkdownTextContent } from '@/components/assistant-ui/markdown-text'
import { MessageTimelineTimestamp } from '@/components/assistant-ui/thread/timeline-timestamp'
import { SCAFFOLD_LABEL_CLASS, ScaffoldRow } from '@/components/chat/scaffold-row'
import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import { renderMediaTags } from '@/lib/chat-messages/parts'
import type { ScheduledReportContent } from '@/lib/chat-messages/scheduled-report'
import { useForcedTextDirection } from '@/store/text-direction'
import { notifyThreadEditOpen } from '@/store/thread-scroll'

interface ScheduledReportProps extends ScheduledReportContent {
  editable?: boolean
  attachmentRefs?: readonly string[]
  /** When false, renders inside an enclosing MessagePrimitive.Root (e.g. SystemMessage). */
  standalone?: boolean
  role?: 'user' | 'assistant'
}

export function ScheduledReport({
  title,
  body,
  diagnostics,
  editable = false,
  attachmentRefs = [],
  standalone = true,
  role = 'user'
}: ScheduledReportProps) {
  const copy = useI18n().t.assistant.thread
  const textDirection = useForcedTextDirection()
  // A manual run can succeed even when no target received its output.
  const deliveryFailure = diagnostics?.match(/^Delivery target: .*delivery FAILED:.*$/m)?.[0]
  const hasBody = body.trim().length > 0

  const content = (
    <>
      <div className="pl-(--message-text-indent)" data-conversation-scaffold="">
        <ScaffoldRow
          trailing={
            <>
              <span> </span>
              <MessageTimelineTimestamp />
            </>
          }
        >
          <span className={SCAFFOLD_LABEL_CLASS}>{diagnostics ? title : `Cron delivery: ${title}`}</span>
        </ScaffoldRow>
      </div>
      {deliveryFailure && (
        <p className="mt-1 pl-(--message-text-indent) wrap-anywhere text-sm font-medium text-destructive">
          {deliveryFailure}
        </p>
      )}
      {/* Reuse the no-app-chrome policy: report prose is not a plugin directive
          or an artifact registration, even when an older mirror has only a prefix. */}
      {hasBody && (
        <div className="mt-1.5 min-w-0 max-w-full wrap-anywhere" data-slot="aui_assistant-message-content">
          <MarkdownTextContent
            isRunning={false}
            scratchpad
            text={renderMediaTags(body)}
            textDirection={textDirection}
          />
        </div>
      )}
      {attachmentRefs.length > 0 && (
        <div
          className="mt-2 mb-1 flex flex-wrap gap-1 pl-(--message-text-indent)"
          data-slot="aui_scheduled-report-attachments"
        >
          <DirectiveContent text={attachmentRefs.join(' ')} />
        </div>
      )}
      {(editable || role === 'assistant') && (
        <ActionBarPrimitive.Root className="mt-1 flex gap-1 pl-(--message-text-indent)">
          <ActionBarPrimitive.Copy asChild>
            <Button size="sm" variant="ghost">
              {copy.copy}
            </Button>
          </ActionBarPrimitive.Copy>
          {editable && (
            <ActionBarPrimitive.Edit asChild>
              <Button
                onClick={event => {
                  if (event.detail === 0) {
                    notifyThreadEditOpen()
                  }
                }}
                onPointerDown={notifyThreadEditOpen}
                size="sm"
                variant="ghost"
              >
                {copy.editMessage}
              </Button>
            </ActionBarPrimitive.Edit>
          )}
        </ActionBarPrimitive.Root>
      )}
    </>
  )

  if (!standalone) {
    return (
      <div className="flex w-full min-w-0 flex-col" data-slot="aui_scheduled-report">
        {content}
      </div>
    )
  }

  return (
    <MessagePrimitive.Root
      className="flex w-full min-w-0 flex-col pb-(--conversation-turn-gap)"
      data-role={role}
      data-slot="aui_scheduled-report"
    >
      {content}
    </MessagePrimitive.Root>
  )
}
