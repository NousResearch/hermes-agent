import type { ReactNode } from 'react'

import { useI18n } from '@/i18n'

/** What an approval menu has to say above its modes, as sentences: the shell uppercases menu labels. */
export function ApprovalMenuNotes({ managed, read, yolo }: { managed: boolean; read: boolean; yolo: boolean }) {
  const copy = useI18n().t.shell.approvalMode

  return (
    <>
      {!read && <Note>{copy.unreadDescription}</Note>}
      {yolo && <Note>{copy.yoloDescription}</Note>}
      {managed && <Note>{copy.managedDescription}</Note>}
    </>
  )
}

const Note = ({ children }: { children: ReactNode }) => (
  <p className="px-2.5 py-1 text-[0.6875rem] leading-snug text-(--ui-text-tertiary)">{children}</p>
)
