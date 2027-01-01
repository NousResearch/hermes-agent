import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import type { IndexedChat } from '@/store/library-items'

import type { ArtifactRecord } from '../artifacts/artifact-utils'
import { $widthClass } from '../redesign/breakpoints'

import { ItemTable } from './library-collections'

const PATH = '/work/launch/a-file-name-far-too-long-for-a-phone-column.pdf'

const item = (value: string, profile: string): ArtifactRecord => ({
  href: value,
  id: `${profile}:${value}`,
  kind: 'document',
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
  render(<ItemTable chats={chats} items={items} onOpen={vi.fn()} onOpenChat={onOpenChat} />)

  return onOpenChat
}

const openMenu = (trigger: HTMLElement) => {
  fireEvent.keyDown(trigger, { key: 'Enter' })

  return screen.findByRole('menu')
}

afterEach(() => {
  cleanup()
  $widthClass.set('wide')
  vi.unstubAllGlobals()
})

it('gives a compact row its full path and actions, on the machine that owns the file', async () => {
  const saveGatewayFile = vi.fn().mockResolvedValue({ saved: true })
  const writeClipboard = vi.fn().mockResolvedValue(true)
  vi.stubGlobal('hermesDesktop', { saveGatewayFile, writeClipboard })
  $widthClass.set('compact')
  // The same path in two chats that share an id: only the owner tells them apart.
  const ops = item(PATH, 'ops')
  const onOpenChat = mount([item(PATH, 'design'), ops])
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

it('leaves a wider table without the menu: its columns hold the path and the actions', () => {
  mount([item(PATH, 'design')])

  expect(screen.queryByRole('button', { name: /^Actions for/ })).toBeNull()
  expect(screen.getAllByRole('columnheader')).toHaveLength(5)
})
