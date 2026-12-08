import type { ReactNode } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Dialog, DialogClose, DialogContent } from '@/components/ui/dialog'
import { useI18n } from '@/i18n'
import { X } from '@/lib/icons'

import type { CatalogEntry } from './catalog-data'

interface CatalogDetailDialogProps {
  open: boolean
  onOpenChange: (open: boolean) => void
  /** Return after calling `event.preventDefault()` to consume Escape inside the dialog (e.g. closing an inline editor). */
  onEscapeKeyDown?: (event: KeyboardEvent) => void
  /** On-screen order to page through; wraps at both ends. */
  order: CatalogEntry[]
  selectedId: string
  onSelect: (id: string) => void
  children: ReactNode
}

const EDITABLE = 'input, textarea, [contenteditable="true"]'

export function CatalogDetailDialog({
  open,
  onOpenChange,
  onEscapeKeyDown,
  order,
  selectedId,
  onSelect,
  children
}: CatalogDetailDialogProps) {
  const { t } = useI18n()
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
      className={
        delta < 0
          ? 'absolute -left-14 top-1/2 -translate-y-1/2 max-sm:left-2'
          : 'absolute -right-14 top-1/2 -translate-y-1/2 max-sm:right-2'
      }
      onClick={() => step(delta)}
      size="icon-lg"
      variant="ghost"
    >
      <Codicon name={delta < 0 ? 'chevron-left' : 'chevron-right'} />
    </Button>
  )

  // The detail art is full-bleed and can be any value, light or dark. A fixed dark disc with white
  // ink keeps the X's own contrast at 8:1 or better over either polarity (and in either theme),
  // while the hairline ring keeps its edge visible on artwork that is near-black.
  const closeButton = (
    <DialogClose asChild data-slot="dialog-close-button">
      <Button
        aria-label={t.common.close}
        className="absolute right-3 top-3 z-20 rounded-full bg-black/70 text-white ring-1 ring-white/35 backdrop-blur-sm hover:bg-black/80 hover:text-white"
        data-catalog-detail-close
        size="icon-sm"
        variant="ghost"
      >
        <X className="size-4" />
        <span className="sr-only">{t.common.close}</span>
      </Button>
    </DialogClose>
  )

  return (
    <Dialog onOpenChange={onOpenChange} open={open}>
      <DialogContent
        aria-describedby={undefined}
        bodyClassName="gap-5 p-0 [scrollbar-width:none] [&::-webkit-scrollbar]:hidden"
        chrome={
          <>
            {pageable && (
              <>
                {pager(-1)}
                {pager(1)}
              </>
            )}
            {closeButton}
          </>
        }
        className="max-w-2xl"
        // Focus returns to the card of the entry the user paged to, when it's rendered.
        onCloseAutoFocus={event => {
          // The drilled page keeps the discovery mounted (hidden) behind the category rows, so the
          // same entry id exists twice: focus the visible trigger, never the hidden shelf's copy.
          const trigger = [
            ...document.querySelectorAll<HTMLElement>(
              `[data-entry-id="${CSS.escape(selectedId)}"] [aria-haspopup="dialog"]`
            )
          ].find(node => !node.closest('[hidden]'))

          if (!trigger) {
            return
          }

          event.preventDefault()
          trigger.focus({ preventScroll: true })
        }}
        onEscapeKeyDown={onEscapeKeyDown}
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
        showCloseButton={false}
      >
        {children}
      </DialogContent>
    </Dialog>
  )
}
