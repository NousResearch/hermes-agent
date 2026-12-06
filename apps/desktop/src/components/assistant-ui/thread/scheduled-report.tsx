import { ActionBarPrimitive, MessagePrimitive } from '@assistant-ui/react'

import { DirectiveContent } from '@/components/assistant-ui/directive-text'
import { MarkdownTextContent } from '@/components/assistant-ui/markdown-text'
import { MessageTimelineTimestamp } from '@/components/assistant-ui/thread/timeline-timestamp'
import { SCAFFOLD_LABEL_CLASS, ScaffoldRow } from '@/components/chat/scaffold-row'
import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import { renderMediaTags } from '@/lib/chat-messages/parts'
import type { ScheduledReportContent } from '@/lib/chat-messages/scheduled-report'

interface ScheduledReportProps extends ScheduledReportContent {
  editable?: boolean
  attachmentRefs?: readonly string[]
}

export function ScheduledReport({ title, body, editable = false, attachmentRefs = [] }: ScheduledReportProps) {
  const copy = useI18n().t.assistant.thread

  return (
    <MessagePrimitive.Root
      className="flex w-full min-w-0 flex-col pb-(--conversation-turn-gap)"
      data-slot="aui_scheduled-report"
    >
      <div data-conversation-scaffold="">
        <ScaffoldRow
          trailing={
            <>
              <span> </span>
              <MessageTimelineTimestamp />
            </>
          }
        >
          <span className={SCAFFOLD_LABEL_CLASS}>Cron delivery: {title}</span>
        </ScaffoldRow>
      </div>
      {/* Reuse the no-app-chrome policy: report prose is not a plugin directive
          or an artifact registration, even when an older mirror has only a prefix. */}
      <MarkdownTextContent isRunning={false} scratchpad text={renderMediaTags(body)} />
      {attachmentRefs.length > 0 && (
        <div className="mb-2 flex flex-wrap gap-1" data-slot="aui_scheduled-report-attachments">
          <DirectiveContent text={attachmentRefs.join(' ')} />
        </div>
      )}
      {editable && (
        <ActionBarPrimitive.Root className="flex gap-1">
          <ActionBarPrimitive.Copy asChild>
            <Button size="sm" variant="ghost">
              {copy.copy}
            </Button>
          </ActionBarPrimitive.Copy>
          <ActionBarPrimitive.Edit asChild>
            <Button size="sm" variant="ghost">
              {copy.editMessage}
            </Button>
          </ActionBarPrimitive.Edit>
        </ActionBarPrimitive.Root>
      )}
    </MessagePrimitive.Root>
  )
}
