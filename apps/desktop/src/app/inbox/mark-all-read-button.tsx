import { useStore } from '@nanostores/react'

import { TitlebarIcon } from '@/app/shell/titlebar-icon'
import { Button } from '@/components/ui/button'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { $inboxItems, $inboxMarkingAll, markAllInboxRead } from '@/store/inbox'
import { notifyError } from '@/store/notifications'

/** Header action: clear every unread result at once. Shown only while there is something to clear or save. */
export function MarkAllReadButton() {
  const { t } = useI18n()
  const saving = useStore($inboxMarkingAll)
  const unread = useStore($inboxItems).some(item => item.unread)

  if (!unread && !saving) {
    return null
  }

  return (
    <Tip label={t.sidebar.markAllRead}>
      <Button
        aria-label={t.sidebar.markAllRead}
        className="text-(--ui-text-tertiary) hover:bg-(--chrome-action-hover) hover:text-foreground"
        disabled={saving}
        onClick={() => void markAllInboxRead().catch(error => notifyError(error, t.inbox.markAllReadFailed))}
        size="icon-titlebar"
        variant="ghost"
      >
        {saving ? <TitlebarIcon name="loading" spinning /> : <TitlebarIcon name="check-all" />}
      </Button>
    </Tip>
  )
}
