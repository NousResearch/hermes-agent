import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { $fileHistoryTarget } from '@/store/file-history'

import type { ArtifactRecord } from '../artifacts/artifact-utils'
import type { IndexedChat } from '../artifacts/item-index-snapshot'
import { $widthClass } from '../redesign/breakpoints'

import { ItemTable } from './library-collections'

const PATH = '/work/launch/a-file-name-far-too-long-for-a-phone-column.pdf'

const item = (kind: 'file' | 'link', value: string, profile: string): ArtifactRecord => ({
  href: value,
  id: `${profile}:${value}`,
  kind,
  label: value.split('/').pop()!,
  profile,
  sessionId: 'shared',
  sessionTitle: 'Launch',
  timestamp: 1000,
  value
})

const chat = (connectionId: string, profile: string): IndexedChat =>
  ({ connectionId, profile, sessionId: 'shared', title: `Launch ${profile}` }) as IndexedChat

const chats = { a: chat('studio', 'design'), b: chat('laptop', 'ops') }

function mount(items: ArtifactRecord[]) {
  const onOpenChat = vi.fn()
  render(<ItemTable chats={chats} filter="all" items={items} onOpen={vi.fn()} onOpenChat={onOpenChat} />)

  return onOpenChat
}

const openMenu = (trigger: HTMLElement) => {
  fireEvent.keyDown(trigger, { key: 'Enter' })

  return screen.findByRole('menu')
}

afterEach(() => {
  cleanup()
  $widthClass.set('wide')
  $fileHistoryTarget.set(null)
  vi.unstubAllGlobals()
})

it('gives a compact row its full path and actions, on the machine that owns the file', async () => {
  const saveGatewayFile = vi.fn().mockResolvedValue({ saved: true })
  const writeClipboard = vi.fn().mockResolvedValue(true)
  vi.stubGlobal('hermesDesktop', { saveGatewayFile, writeClipboard })
  $widthClass.set('compact')
  // The same path in two chats that share an id: only the owner tells them apart.
  const ops = item('file', PATH, 'ops')
  const onOpenChat = mount([item('file', PATH, 'design'), ops])
  const trigger = screen.getAllByRole('button', { name: /^Actions for a-file-name/ })[1]!

  let menu = await openMenu(trigger)
  expect(within(menu).getByText(PATH)).toBeTruthy()
  fireEvent.click(within(menu).getByRole('menuitem', { name: 'Copy path' }))
  await waitFor(() => expect(writeClipboard).toHaveBeenCalledWith(PATH))
  fireEvent.click(within(menu).getByRole('menuitem', { name: 'Download' }))
  await waitFor(() =>
    expect(saveGatewayFile).toHaveBeenCalledWith(
      expect.objectContaining({ connectionId: 'laptop', path: PATH, profile: 'ops', sessionId: 'shared' })
    )
  )

  menu = await openMenu(trigger)
  fireEvent.click(within(menu).getByRole('menuitem', { name: 'Open chat' }))
  expect(onOpenChat).toHaveBeenCalledWith(ops)
})

it('opens a file row version history from the narrow menu, where the location column is hidden', async () => {
  $widthClass.set('compact')
  mount([item('file', PATH, 'design')])
  const menu = await openMenu(screen.getByRole('button', { name: /^Actions for/ }))
  fireEvent.click(within(menu).getByRole('menuitem', { name: 'Version history' }))
  expect($fileHistoryTarget.get()).toMatchObject({ kind: 'stored', path: PATH, storedId: 'shared' })
})

it('offers a link its URL, never a download, and leaves wider tables without the menu', async () => {
  mount([item('link', 'https://example.com/guide', 'design')])
  expect(screen.queryByRole('button', { name: /^Actions for/ })).toBeNull()
  expect(screen.getAllByRole('columnheader')).toHaveLength(5)
  cleanup()

  $widthClass.set('compact')
  mount([item('link', 'https://example.com/guide', 'design')])
  const menu = await openMenu(screen.getByRole('button', { name: /^Actions for/ }))
  expect(
    within(menu)
      .getAllByRole('menuitem')
      .map(row => row.textContent)
  ).toEqual(['Copy URL', 'Open link', 'Open chat'])
})
