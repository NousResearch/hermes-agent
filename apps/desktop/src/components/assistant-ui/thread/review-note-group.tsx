import { ThreadPrimitive } from '@assistant-ui/react'
import { type ComponentProps, type FC, useState } from 'react'

import { SCAFFOLD_GLYPH_CLASS, SCAFFOLD_LABEL_CLASS, ScaffoldRow } from '@/components/chat/scaffold-row'
import { ToolIcon } from '@/components/ui/tool-icon'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'

interface ReviewNoteGroupProps {
  components: ComponentProps<typeof ThreadPrimitive.MessageByIndex>['components']
  /** Consecutive self-improvement review notices, oldest first. */
  ids: readonly string[]
}

/**
 * Consecutive self-improvement review notices as one line, the way a run of
 * thoughts folds: a session whose background review ran many times filled the
 * transcript with one row per review. The line expands into every notice.
 */
export const ReviewNoteGroup: FC<ReviewNoteGroupProps> = ({ components, ids }) => {
  const { t } = useI18n()
  const [open, setOpen] = useState(false)

  return (
    <div className="flex w-full min-w-0 flex-col self-start" data-slot="aui_review-group">
      <div data-conversation-scaffold="">
        <ScaffoldRow onToggle={() => setOpen(!open)} open={open}>
          <span className={cn(SCAFFOLD_GLYPH_CLASS, 'tool-memory-legendary-glyph')}>
            <ToolIcon className="text-(--tool-memory-legendary-icon)" name="brain" size="0.875rem" />
          </span>
          <span className={cn(SCAFFOLD_LABEL_CLASS, 'tool-memory-legendary-title min-w-0 truncate')}>
            {t.assistant.thread.reviewGroup(ids.length)}
          </span>
        </ScaffoldRow>
      </div>
      {open && (
        <div className="flex min-w-0 flex-col pl-5" data-slot="aui_review-group-notes">
          {ids.map(id => (
            <ThreadPrimitive.Unstable_MessageById components={components} key={id} messageId={id} />
          ))}
        </div>
      )}
    </div>
  )
}
