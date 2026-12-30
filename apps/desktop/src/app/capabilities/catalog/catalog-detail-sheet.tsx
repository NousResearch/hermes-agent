import { type ReactNode, useRef } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Sheet, SHEET_INSET, SheetCloseButton, SheetContent, useSheetExitPayload } from '@/components/ui/sheet'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'

import type { CatalogEntry } from './catalog-data'

interface CatalogDetailSheetProps {
  open: boolean
  onOpenChange: (open: boolean) => void
  /** Return after calling `event.preventDefault()` to consume Escape inside the sheet (e.g. closing an inline editor). */
  onEscapeKeyDown?: (event: KeyboardEvent) => void
  /** On-screen order to page through; wraps at both ends. */
  order: CatalogEntry[]
  selectedId: string
  onSelect: (id: string) => void
  children: ReactNode
}

const EDITABLE = 'input, textarea, [contenteditable="true"]'
const FOCUSABLE = 'a[href], button:not(:disabled), input:not(:disabled), textarea:not(:disabled)'

const OPEN_LAYER = ':is([data-slot="dialog-content"], [data-slot="sheet-content"])[data-state="open"]'

/** The dialog or sheet that opened as this one closed. One that holds the card is only what the catalog
 *  sits in, such as the New agent dialog. */
const layerOver = (card: HTMLElement) =>
  [...document.querySelectorAll<HTMLElement>(OPEN_LAYER)].findLast(layer => !layer.contains(card))

export function CatalogDetailSheet({
  open,
  onOpenChange,
  onEscapeKeyDown,
  order,
  selectedId,
  onSelect,
  children
}: CatalogDetailSheetProps) {
  const { t } = useI18n()
  const body = useRef<HTMLDivElement>(null)
  const opener = useRef<Element | null>(null)
  // A chip that closes the sheet also moves the selection: the entry last shown stays through the exit,
  // and is the one focus goes back to.
  const { payload, release } = useSheetExitPayload(open ? { children, selectedId } : null)
  const shown = payload ?? { children, selectedId }
  const pageable = order.length > 1

  const step = (delta: number) => {
    if (!pageable) {
      return
    }

    const index = order.findIndex(entry => entry.id === selectedId)
    onSelect(order[(index + delta + order.length) % order.length].id)
  }

  const pager = (delta: -1 | 1) => (
    <Button
      aria-label={delta < 0 ? t.ui.pagination.previous : t.ui.pagination.next}
      onClick={() => step(delta)}
      size="icon-lg"
      variant="ghost"
    >
      <Codicon name={delta < 0 ? 'chevron-left' : 'chevron-right'} />
    </Button>
  )

  return (
    <Sheet onOpenChange={onOpenChange} open={open}>
      <SheetContent
        aria-describedby={undefined}
        className="outline-none"
        data-page-surface=""
        // Focus returns to the card of the entry the user paged to, or to what opened the sheet when
        // that card isn't rendered.
        onCloseAutoFocus={event => {
          // The drilled page keeps the discovery mounted (hidden) behind the category rows, so the
          // same entry id exists twice: focus the visible trigger, never the hidden shelf's copy.
          const trigger =
            [
              ...document.querySelectorAll<HTMLElement>(
                `[data-entry-id="${CSS.escape(shown.selectedId)}"] [aria-haspopup="dialog"]`
              )
            ].find(node => !node.closest('[hidden]')) ?? opener.current

          if (!(trigger instanceof HTMLElement) || !trigger.isConnected) {
            return
          }

          event.preventDefault()
          const layer = layerOver(trigger)
          const held = layer?.contains(document.activeElement) ? (document.activeElement as HTMLElement) : layer
          trigger.focus({ preventScroll: true })
          // An action here opened its own dialog. Entering it from the card makes the card what that dialog
          // returns focus to; what it already focused keeps focus.
          held?.focus({ preventScroll: true })
        }}
        onEscapeKeyDown={onEscapeKeyDown}
        onExitComplete={release}
        onKeyDown={event => {
          if (
            (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') ||
            (event.target as HTMLElement).closest(EDITABLE)
          ) {
            return
          }

          event.preventDefault()
          step(event.key === 'ArrowLeft' ? -1 : 1)
        }}
        // The entry's own first control takes focus, not the pager above it.
        onOpenAutoFocus={event => {
          opener.current = document.activeElement
          const first = body.current?.querySelector<HTMLElement>(FOCUSABLE)

          if (first) {
            event.preventDefault()
            first.focus({ preventScroll: true })
          }
        }}
        showCloseButton={false}
        size="extraWide"
      >
        {/* Pinned above the scroller, so the controls never sit on the artwork. */}
        <div
          className={cn('shrink-0 pt-[calc(env(safe-area-inset-top,0px)+0.5rem)] pb-2', SHEET_INSET.x)}
          data-catalog-detail-controls
        >
          <div className="-mr-3 flex items-center justify-end gap-1">
            {pageable && (
              <>
                {pager(-1)}
                {pager(1)}
              </>
            )}
            <SheetCloseButton
              aria-label={t.common.close}
              asDialogClose
              className="grid size-10 place-items-center"
              data-catalog-detail-close
            />
          </div>
        </div>
        {/* CatalogDetail scrolls its parent to the top on a new entry: keep it a direct child. */}
        <div
          className="min-h-0 flex-1 overflow-y-auto [scrollbar-width:none] [&::-webkit-scrollbar]:hidden"
          data-sheet-scroll=""
          ref={body}
        >
          {shown.children}
        </div>
      </SheetContent>
    </Sheet>
  )
}
