import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { ActionsContextMenu, ActionsMenu, type MenuKit, renderActionItem } from './actions-menu'

afterEach(cleanup)

it.each(['dropdown', 'context'] as const)('defers %s items until opened and reads the latest actions', async kind => {
  const selected = vi.fn()
  const items = vi.fn((kit: MenuKit) => <kit.Item onSelect={selected}>Original action</kit.Item>)
  const nextItems = vi.fn((kit: MenuKit) => <kit.Item onSelect={selected}>Latest action</kit.Item>)
  const Menu = kind === 'dropdown' ? ActionsMenu : ActionsContextMenu

  const view = (renderItems: typeof items) => (
    <Menu items={renderItems}>
      <button type="button">Actions</button>
    </Menu>
  )

  const { rerender } = render(view(items))
  expect(items).not.toHaveBeenCalled()
  rerender(view(nextItems))
  expect(nextItems).not.toHaveBeenCalled()

  const trigger = screen.getByRole('button', { name: 'Actions' })

  if (kind === 'dropdown') {
    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
  } else {
    fireEvent.contextMenu(trigger, { clientX: 20, clientY: 20 })
  }

  fireEvent.click(await screen.findByRole('menuitem', { name: 'Latest action' }))
  expect(selected).toHaveBeenCalledTimes(1)
  await waitFor(() => expect(screen.queryByRole('menu')).toBeNull())
  const callsAfterClose = nextItems.mock.calls.length
  rerender(view(nextItems))
  expect(nextItems).toHaveBeenCalledTimes(callsAfterClose)
})

it.each(['dropdown', 'context'] as const)('advertises a row shortcut beside its label in a %s menu', async kind => {
  const Menu = kind === 'dropdown' ? ActionsMenu : ActionsContextMenu

  render(
    <Menu items={kit => renderActionItem(kit, { label: 'Archive', onSelect: () => {}, shortcut: { key: 'a' } })}>
      <button type="button">Actions</button>
    </Menu>
  )

  const trigger = screen.getByRole('button', { name: 'Actions' })

  if (kind === 'dropdown') {
    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
  } else {
    fireEvent.contextMenu(trigger, { clientX: 20, clientY: 20 })
  }

  // The chip is decoration: the row is still reachable by its label alone.
  const archive = await screen.findByRole('menuitem', { name: 'Archive' })
  expect(within(archive).getByText('A')).toBeTruthy()
  expect(archive.getAttribute('aria-keyshortcuts')).toBe('A')
})

it.each(['dropdown', 'context'] as const)(
  'runs the row for a single keypress, and only for an enabled row (%s)',
  async kind => {
    const archived = vi.fn()
    const deleted = vi.fn()
    const Menu = kind === 'dropdown' ? ActionsMenu : ActionsContextMenu

    render(
      <Menu
        items={kit => (
          <>
            {renderActionItem(kit, { label: 'Archive', onSelect: archived, shortcut: { key: 'a' } })}
            {renderActionItem(kit, { disabled: true, label: 'Delete', onSelect: deleted, shortcut: { key: 'd' } })}
            {renderActionItem(kit, { label: 'Export', onSelect: () => {} })}
          </>
        )}
      >
        <button type="button">Actions</button>
      </Menu>
    )

    const trigger = screen.getByRole('button', { name: 'Actions' })

    if (kind === 'dropdown') {
      fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
    } else {
      fireEvent.contextMenu(trigger, { clientX: 20, clientY: 20 })
    }

    await screen.findByRole('menuitem', { name: 'Archive' })
    const menu = screen.getByRole('menu')

    // A chord belongs to the global keybinds; a disabled row keeps its key dead;
    // a row without a key does nothing.
    fireEvent.keyDown(menu, { ctrlKey: true, key: 'a' })
    fireEvent.keyDown(menu, { key: 'd' })
    fireEvent.keyDown(menu, { key: 'e' })
    expect(archived).not.toHaveBeenCalled()
    expect(deleted).not.toHaveBeenCalled()
    expect(screen.getByRole('menu')).toBeTruthy()

    fireEvent.keyDown(menu, { key: 'a' })
    expect(archived).toHaveBeenCalledTimes(1)
    await waitFor(() => expect(screen.queryByRole('menu')).toBeNull())
  }
)
