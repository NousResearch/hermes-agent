import { useStore } from '@nanostores/react'

import { $callReminder, acceptCallReminder, declineCallReminder, reminderScope } from '@/app/meet/call-reminders'
import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import { meetGatewayIdentity } from '@/store/meet'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection } from '@/store/session'

/**
 * The local "call starting" prompt. Shown only for the window's current
 * gateway + profile; its one action opens the Meeting notes dialog, which
 * still asks for consent before anything starts.
 */
export function MeetCallReminder({ onOpenNotes }: { onOpenNotes: () => void }) {
  const { t } = useI18n()
  const r = t.meet.reminder
  const reminder = useStore($callReminder)
  const profile = useStore($activeGatewayProfile)
  const gateway = meetGatewayIdentity(useStore($connection))

  if (!reminder || reminder.scope !== reminderScope({ profile, gateway })) {
    return null
  }

  return (
    <div
      className="bg-background fixed right-4 bottom-4 z-50 flex max-w-sm flex-col gap-2 rounded-md border p-3 text-sm shadow-md"
      data-meet-call-reminder={reminder.source}
      role="alertdialog"
    >
      <span className="font-medium">{reminder.title ? r.titled(reminder.title) : r.untitled}</span>
      <span className="text-muted-foreground text-xs">{r.detail(reminder.source)}</span>
      <div className="flex justify-end gap-2">
        <Button onClick={() => declineCallReminder()} type="button" variant="ghost">
          {r.decline}
        </Button>
        <Button onClick={() => acceptCallReminder(onOpenNotes)} type="button">
          {r.openNotes}
        </Button>
      </div>
    </div>
  )
}
