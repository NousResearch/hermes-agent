import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { useState } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { SheetTitle } from '@/components/ui/sheet'
import { EN_CATALOG } from '@/i18n'

import type { CatalogEntry } from './catalog-data'
import { CatalogDetailSheet } from './catalog-detail-sheet'

const entry = { id: 'plugins:demo', name: 'demo' } as CatalogEntry
const { next: NEXT, previous: PREVIOUS } = EN_CATALOG.ui.pagination

afterEach(cleanup)

const renderSheet = (onOpenChange = vi.fn()) =>
  render(
    <CatalogDetailSheet onOpenChange={onOpenChange} onSelect={() => {}} open order={[entry]} selectedId={entry.id}>
      <SheetTitle>demo</SheetTitle>
    </CatalogDetailSheet>
  )

it('closes through the sheet root', () => {
  const onOpenChange = vi.fn()
  renderSheet(onOpenChange)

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
        <CatalogDetailSheet
          onOpenChange={setOpen}
          onSelect={() => {}}
          open={open}
          order={[entry]}
          selectedId={entry.id}
        >
          <SheetTitle>demo</SheetTitle>
        </CatalogDetailSheet>
      </>
    )
  }

  const { container } = render(<Harness />)

  // Radix marks the page outside the modal aria-hidden, so a role query cannot reach it; the DOM
  // query picks the visible duplicate the way the sheet's own focus restore must.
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

const entries = ['alpha', 'beta', 'gamma'].map(name => ({ id: `plugins:${name}`, name }) as CatalogEntry)

/** Cards for all but the last entry (it is past the rendered page), and the sheet over them. */
function Paged({ onEscapeKeyDown }: { onEscapeKeyDown?: (event: KeyboardEvent) => void }) {
  const [open, setOpen] = useState(false)
  const [id, setId] = useState(entries[0].id)
  const entry = entries.find(item => item.id === id)!

  return (
    <>
      {entries.slice(0, -1).map(item => (
        <div data-entry-id={item.id} key={item.id}>
          <button
            aria-haspopup="dialog"
            onClick={() => {
              setId(item.id)
              setOpen(true)
            }}
            type="button"
          >
            {item.name} card
          </button>
        </div>
      ))}
      <CatalogDetailSheet
        onEscapeKeyDown={onEscapeKeyDown}
        onOpenChange={setOpen}
        onSelect={setId}
        open={open}
        order={entries}
        selectedId={id}
      >
        <div>
          <SheetTitle>{entry.name}</SheetTitle>
          <button type="button">Install</button>
          <input aria-label="Editor" />
          {/* A filter chip closes the detail and drops the selection in one go. */}
          <button
            onClick={() => {
              setOpen(false)
              setId(entries[0].id)
            }}
            type="button"
          >
            Chip
          </button>
        </div>
      </CatalogDetailSheet>
    </>
  )
}

const openPaged = async (name: string, props = {}) => {
  render(<Paged {...props} />)
  const card = screen.getByRole('button', { name: `${name} card` })
  card.focus()
  fireEvent.click(card)

  return { card, sheet: await screen.findByRole('dialog', { name }) }
}

const title = () => screen.getByRole('dialog').getAttribute('aria-labelledby')
const shownName = () => screen.getByRole('dialog').ownerDocument.getElementById(title()!)!.textContent

it('pages with the arrow keys and the pinned buttons, wraps both ways, and leaves text fields their arrows', async () => {
  const { sheet } = await openPaged('alpha')

  fireEvent.keyDown(sheet, { key: 'ArrowLeft' })
  expect(shownName()).toBe('gamma')
  fireEvent.keyDown(sheet, { key: 'ArrowRight' })
  expect(shownName()).toBe('alpha')
  fireEvent.click(screen.getByRole('button', { name: NEXT }))
  expect(shownName()).toBe('beta')
  fireEvent.click(screen.getByRole('button', { name: PREVIOUS }))
  expect(shownName()).toBe('alpha')
  fireEvent.keyDown(screen.getByRole('textbox', { name: 'Editor' }), { key: 'ArrowRight' })
  expect(shownName()).toBe('alpha')
})

it('keeps Previous, Next and Close out of the scrolling body, and starts focus in the entry', async () => {
  const { sheet } = await openPaged('alpha')
  const scroller = sheet.querySelector('[data-sheet-scroll]')!

  expect(sheet.dataset.sheetSize).toBe('extraWide')

  for (const name of [PREVIOUS, NEXT, 'Close']) {
    expect(scroller.contains(screen.getByRole('button', { name }))).toBe(false)
  }

  expect(scroller.contains(screen.getByRole('heading', { name: 'alpha' }))).toBe(true)
  expect(sheet.ownerDocument.activeElement).toBe(screen.getByRole('button', { name: 'Install' }))
})

it('lets the page consume Escape, and otherwise closes on it', async () => {
  const onEscapeKeyDown = vi.fn((event: KeyboardEvent) => event.preventDefault())
  const { sheet } = await openPaged('alpha', { onEscapeKeyDown })

  fireEvent.keyDown(sheet, { key: 'Escape' })
  expect(onEscapeKeyDown).toHaveBeenCalledOnce()
  expect(screen.getByRole('dialog')).toBeTruthy()

  onEscapeKeyDown.mockImplementation(() => {})
  fireEvent.keyDown(sheet, { key: 'Escape' })
  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
})

it('returns focus to the card paged to, or to the opener when that card is not rendered', async () => {
  const { card, sheet } = await openPaged('alpha')
  const active = () => card.ownerDocument.activeElement

  fireEvent.keyDown(sheet, { key: 'ArrowRight' })
  fireEvent.keyDown(sheet, { key: 'Escape' })
  await waitFor(() => expect(active()).toBe(screen.getByRole('button', { name: 'beta card' })))

  card.focus()
  fireEvent.click(card)
  fireEvent.keyDown(await screen.findByRole('dialog', { name: 'alpha' }), { key: 'ArrowLeft' })
  expect(shownName()).toBe('gamma')
  fireEvent.keyDown(screen.getByRole('dialog'), { key: 'Escape' })
  await waitFor(() => expect(active()).toBe(card))
})

it('keeps showing the same entry while it slides out, then focuses that entry', async () => {
  const finishers: (() => void)[] = []

  // jsdom has no Web Animations: every animation stays running until the test finishes it.
  const animate = vi.fn(() => {
    const animation = {
      cancel() {},
      onfinish: null as (() => void) | null,
      pause() {},
      play() {},
      playState: 'running'
    }
    finishers.push(() => animation.onfinish?.())

    return animation
  })
  Object.defineProperty(Element.prototype, 'animate', { configurable: true, value: animate })

  try {
    const { sheet } = await openPaged('beta')

    fireEvent.click(screen.getByRole('button', { name: 'Chip' }))
    expect(sheet.isConnected).toBe(true)
    expect(sheet.querySelector('h2')?.textContent).toBe('beta')

    act(() => finishers.forEach(finish => finish()))
    await waitFor(() => expect(sheet.isConnected).toBe(false))
    await waitFor(() =>
      expect(sheet.ownerDocument.activeElement).toBe(screen.getByRole('button', { name: 'beta card' }))
    )
  } finally {
    Reflect.deleteProperty(Element.prototype, 'animate')
  }
})
