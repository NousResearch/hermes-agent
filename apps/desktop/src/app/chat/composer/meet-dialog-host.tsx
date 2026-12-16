import { createContext, type ReactNode, useCallback, useContext, useEffect, useMemo, useState } from 'react'

import { installCallReminders } from '@/app/meet/call-reminders'

import { MeetCallReminder } from './meet-call-reminder'
import { MeetDialog } from './meet-dialog'

const MeetDialogContext = createContext<(() => void) | null>(null)

// Every composer mounts a host; only the earliest still mounted shows the
// call reminder, so one window never stacks a prompt per tile.
const reminderHosts: symbol[] = []
const hostListeners = new Set<() => void>()

function useIsReminderHost(): boolean {
  const [id] = useState(() => Symbol('meet-host'))
  const [primary, setPrimary] = useState(false)

  useEffect(() => {
    const update = () => setPrimary(reminderHosts[0] === id)
    reminderHosts.push(id)
    hostListeners.add(update)
    hostListeners.forEach(listener => listener())
    const uninstall = installCallReminders()

    return () => {
      reminderHosts.splice(reminderHosts.indexOf(id), 1)
      hostListeners.delete(update)
      hostListeners.forEach(listener => listener())
      uninstall()
    }
  }, [id])

  return primary
}

/**
 * The one Meeting notes dialog of a composer. It sits above every
 * width-dependent control (fan vs folded menu, the conversation pill, the
 * portal's voice and `…` menus), so resizing a window or tile across the fold
 * never unmounts the dialog and never runs its close-time discard.
 */
export function MeetDialogHost({ children }: { children: ReactNode }) {
  const [open, setOpen] = useState(false)
  const openDialog = useCallback(() => setOpen(true), [])
  const reminderHost = useIsReminderHost()

  return (
    <MeetDialogContext.Provider value={openDialog}>
      {children}
      <MeetDialog onOpenChange={setOpen} open={open} />
      {reminderHost && !open ? <MeetCallReminder onOpenNotes={openDialog} /> : null}
    </MeetDialogContext.Provider>
  )
}

/**
 * Opens the composer's hosted dialog. Outside a host (a control rendered on
 * its own) the caller gets a private dialog to mount next to itself.
 */
export function useMeetDialogLauncher(): { dialog: ReactNode; open: () => void } {
  const hosted = useContext(MeetDialogContext)
  const [open, setOpen] = useState(false)
  const openLocal = useCallback(() => setOpen(true), [])

  return useMemo(
    () =>
      hosted
        ? { dialog: null, open: hosted }
        : { dialog: open ? <MeetDialog onOpenChange={setOpen} open /> : null, open: openLocal },
    [hosted, open, openLocal]
  )
}
