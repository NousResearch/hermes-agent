import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { stubMenuDomApis } from '@/test/jsdom'

import { PortalTabOverflowChip } from './portal-tab-overflow'

beforeEach(() => stubMenuDomApis())
afterEach(() => cleanup())

async function openOverflow() {
  const onCloseAll = vi.fn()

  const tabs = Array.from({ length: 8 }, (_, index) => ({
    active: index === 0,
    closeable: true,
    id: `audit-${index}`,
    label: `Audit tab ${index}`,
    onClose: vi.fn(),
    onSelect: vi.fn()
  }))

  render(<PortalTabOverflowChip hiddenCount={7} onCloseAll={onCloseAll} searchable tabs={tabs} />)
  fireEvent.keyDown(screen.getByRole('button', { name: '7 more tabs' }), { key: 'Enter' })

  const input = await screen.findByRole('textbox', { name: 'Search 8 tabs' })
  await waitFor(() => expect(input.ownerDocument.activeElement).toBe(input))

  return { input, onCloseAll, tabs }
}

it('selects the next overflow tab with ArrowDown then Enter while search keeps focus', async () => {
  const { input, onCloseAll, tabs } = await openOverflow()

  fireEvent.keyDown(input, { key: 'ArrowDown' })
  fireEvent.keyDown(input, { key: 'Enter' })

  expect(tabs[1].onSelect).toHaveBeenCalledOnce()
  expect(tabs[0].onSelect).not.toHaveBeenCalled()
  expect(onCloseAll).not.toHaveBeenCalled()
  expect(screen.queryByRole('textbox', { name: 'Search 8 tabs' })).toBeNull()
})

it.each(['Enter', ' '])('lets focused Close all own %j instead of selecting the highlighted tab', async key => {
  const { onCloseAll, tabs } = await openOverflow()
  const closeAll = screen.getByRole('button', { name: 'Close all' })

  closeAll.focus()
  const allowsNativeActivation = fireEvent.keyDown(closeAll, { key })

  expect(tabs.every(tab => tab.onSelect.mock.calls.length === 0)).toBe(true)
  expect(allowsNativeActivation).toBe(true)
  // jsdom does not synthesize the browser's click default action for keydown.
  fireEvent.click(closeAll)
  expect(onCloseAll).toHaveBeenCalledOnce()
  expect(screen.queryByRole('textbox', { name: 'Search 8 tabs' })).toBeNull()
})

it.each(['Enter', ' '])('lets an individual Close button own %j without selecting a tab', async key => {
  const { onCloseAll, tabs } = await openOverflow()
  const close = screen.getByRole('button', { name: 'Close Audit tab 3' })

  close.focus()
  const allowsNativeActivation = fireEvent.keyDown(close, { key })

  expect(tabs.every(tab => tab.onSelect.mock.calls.length === 0)).toBe(true)
  expect(allowsNativeActivation).toBe(true)
  fireEvent.click(close)
  expect(tabs[3].onClose).toHaveBeenCalledOnce()
  expect(tabs.filter((_, index) => index !== 3).every(tab => tab.onClose.mock.calls.length === 0)).toBe(true)
  expect(onCloseAll).not.toHaveBeenCalled()
  expect(screen.getByRole('textbox', { name: 'Search 8 tabs' })).toBeTruthy()
})

it('keeps ordinary typing and spaces in search while filtering the selectable tabs', async () => {
  const { input, onCloseAll, tabs } = await openOverflow()

  expect(fireEvent.keyDown(input, { key: 'A' })).toBe(true)
  expect(fireEvent.keyDown(input, { key: ' ' })).toBe(true)
  fireEvent.change(input, { target: { value: 'Audit tab 6' } })

  expect(input.ownerDocument.activeElement).toBe(input)
  expect((input as HTMLInputElement).value).toBe('Audit tab 6')
  expect(screen.getAllByRole('option')).toHaveLength(1)
  expect(tabs.every(tab => tab.onSelect.mock.calls.length === 0)).toBe(true)
  expect(onCloseAll).not.toHaveBeenCalled()

  fireEvent.keyDown(input, { key: 'Enter' })
  expect(tabs[6].onSelect).toHaveBeenCalledOnce()
})

it('wraps ArrowUp from the first result to the last while search keeps focus', async () => {
  const { input, tabs } = await openOverflow()

  fireEvent.keyDown(input, { key: 'ArrowUp' })
  expect(input.ownerDocument.activeElement).toBe(input)
  fireEvent.keyDown(input, { key: 'Enter' })

  expect(tabs[7].onSelect).toHaveBeenCalledOnce()
  expect(tabs[0].onSelect).not.toHaveBeenCalled()
})

it('ignores Enter with no search results and lets Escape dismiss without selecting', async () => {
  const { input, onCloseAll, tabs } = await openOverflow()

  fireEvent.change(input, { target: { value: 'no matching tab' } })
  fireEvent.keyDown(input, { key: 'ArrowDown' })
  fireEvent.keyDown(input, { key: 'ArrowUp' })
  fireEvent.keyDown(input, { key: 'Enter' })
  expect(screen.queryAllByRole('option')).toHaveLength(0)
  expect(input.ownerDocument.activeElement).toBe(input)
  expect(tabs.every(tab => tab.onSelect.mock.calls.length === 0)).toBe(true)

  fireEvent.keyDown(input, { key: 'Escape' })
  expect(screen.queryByRole('textbox', { name: 'Search 8 tabs' })).toBeNull()
  expect(onCloseAll).not.toHaveBeenCalled()
})
