import { cleanup, fireEvent, render, screen } from '@testing-library/react'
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

it('keeps the close X on a fixed high-contrast disc over any artwork', () => {
  renderDialog()

  const close = screen.getByRole<HTMLButtonElement>('button', { name: 'Close' })

  // White ink on the fixed dark disc is 8:1 or better over light or dark art, in either theme; the
  // ring keeps its edge visible when the art behind it is near-black.
  expect(close.className).toContain('bg-black/70')
  expect(close.className).toContain('text-white')
  expect(close.className).toContain('ring-white/35')
  expect(close.className).toContain('rounded-full')
})

it('closes through the dialog root', () => {
  const onOpenChange = vi.fn()
  renderDialog(onOpenChange)

  fireEvent.click(screen.getByRole('button', { name: 'Close' }))

  expect(onOpenChange).toHaveBeenCalledWith(false)
})
