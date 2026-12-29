import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { useState } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { DialogTitle } from '@/components/ui/dialog'

import type { CatalogEntry } from './catalog-data'
import { CatalogDetailDialog } from './catalog-detail-dialog'

const entry = { id: 'plugins:demo', name: 'demo' } as CatalogEntry

afterEach(cleanup)

const renderDialog = (onOpenChange = vi.fn()) =>
  render(
    <CatalogDetailDialog onOpenChange={onOpenChange} onSelect={() => {}} open order={[entry]} selectedId={entry.id}>
      <DialogTitle>demo</DialogTitle>
    </CatalogDetailDialog>
  )

it('closes through the dialog root', () => {
  const onOpenChange = vi.fn()
  renderDialog(onOpenChange)

  fireEvent.click(screen.getByRole('button', { name: 'Close' }))

  expect(onOpenChange).toHaveBeenCalledWith(false)
})

it('returns focus to the visible trigger, not a hidden duplicate of the same entry', async () => {
  function Harness() {
    const [open, setOpen] = useState(false)

    return (
      <>
        <div data-entry-id="plugins:demo">
          <div hidden>
            <button aria-haspopup="dialog" type="button">
              hidden copy
            </button>
          </div>
          <button aria-haspopup="dialog" onClick={() => setOpen(true)} type="button">
            visible copy
          </button>
        </div>
        <CatalogDetailDialog
          onOpenChange={setOpen}
          onSelect={() => {}}
          open={open}
          order={[entry]}
          selectedId={entry.id}
        >
          <DialogTitle>demo</DialogTitle>
        </CatalogDetailDialog>
      </>
    )
  }

  const { container } = render(<Harness />)

  // Radix marks the page outside the modal aria-hidden, so a role query cannot reach it; the DOM
  // query picks the visible duplicate the way the dialog's own focus restore must.
  const visible = [
    ...container.querySelectorAll<HTMLButtonElement>('[data-entry-id="plugins:demo"] [aria-haspopup="dialog"]')
  ].find(element => !element.closest('[hidden]'))!

  visible.focus()
  fireEvent.click(visible)
  await screen.findByRole('dialog')

  fireEvent.click(screen.getByRole('button', { name: 'Close' }))

  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
  await waitFor(() => expect(visible.ownerDocument.activeElement).toBe(visible))
})
