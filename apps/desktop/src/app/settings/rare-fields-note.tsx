import { createContext, type ReactNode, useContext, useState } from 'react'
import { createPortal } from 'react-dom'

import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import { openSettingsSearch } from '@/store/command-palette'

import { useSettingsOwner } from './profile-scope'
import { rareFieldsCopy } from './rare-fields-copy'

/** Where the line goes on a page that folds its config fields; undefined draws it in place. */
const NoteSlotContext = createContext<HTMLElement | null | undefined>(undefined)

/** Keeps the line at the end of the page, outside any fold its fields sit in. */
export function RareFieldsNotePage({ children }: { children: ReactNode }) {
  const [slot, setSlot] = useState<HTMLElement | null>(null)

  return (
    <NoteSlotContext.Provider value={slot}>
      {children}
      <div className="contents" data-rare-fields-slot="" ref={setSlot} />
    </NoteSlotContext.Provider>
  )
}

/** The page's last line: how many settings it leaves out, and the search that finds them. */
export function RareFieldsNote({ count }: { count: number }) {
  const { locale, t } = useI18n()
  const owner = useSettingsOwner()
  const slot = useContext(NoteSlotContext)

  if (count === 0 || slot === null) {
    return null
  }

  const note = (
    <p
      className="mt-6 [.global-settings-overview>&]:mt-0 [.agent-settings-body>div>&]:mt-0 flex flex-wrap items-baseline gap-x-2 text-[length:var(--portal-type-meta-size)] text-(--ui-text-tertiary)"
      data-slot="rare-fields-note"
    >
      {rareFieldsCopy(locale).notShown(count)}
      <Button onClick={() => openSettingsSearch(owner)} size="inline" type="button" variant="text">
        {t.settings.search.menuLabel}
      </Button>
    </p>
  )

  return slot ? createPortal(note, slot) : note
}
