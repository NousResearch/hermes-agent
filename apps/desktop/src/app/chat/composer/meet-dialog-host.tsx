import { createContext, type ReactNode, useCallback, useContext, useMemo, useState } from 'react'

import { MeetDialog } from './meet-dialog'

const MeetDialogContext = createContext<(() => void) | null>(null)

/**
 * The one Meeting notes dialog of a composer. It sits above every
 * width-dependent control (fan vs folded menu, the conversation pill, the
 * portal's voice and `…` menus), so resizing a window or tile across the fold
 * never unmounts the dialog and never runs its close-time discard.
 */
export function MeetDialogHost({ children }: { children: ReactNode }) {
  const [open, setOpen] = useState(false)
  const openDialog = useCallback(() => setOpen(true), [])

  return (
    <MeetDialogContext.Provider value={openDialog}>
      {children}
      <MeetDialog onOpenChange={setOpen} open={open} />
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
