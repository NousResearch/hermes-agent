import { useStore } from '@nanostores/react'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import type { ComponentProps } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $layoutTree, noteActiveTreeGroup } from '@/components/pane-shell/tree/store'
import { ContribRender } from '@/contrib/react/boundary'
import { useContributions } from '@/contrib/react/use-contributions'
import { installBrowserTabTitle } from '@/store/browser-tab-title'

// The name on a group chat's tab, through the app's real pane registry: a rename never opens the tab again.
const request = vi.hoisted(() => vi.fn())
vi.mock('@hermes/plugin-sdk', async () => {
  const { pluginSdkMock, createGroupGateway } = await import('./group-test-utils')
  const gateway = createGroupGateway()
  const { en } = await import('@/i18n/en')
  const { CANONICAL_GROUP_LOCALES } = await import('./canonical-group-locales')
  const { captureGroupRequests } = await import('./canonical-group-contract-test-utils')
  const { openPluginWorkspace, setWorkspaceTitle } = await import('@/sdk/open-workspace')

  return {
    ...(await pluginSdkMock(gateway.host)),
    atom,
    useValue: useStore,
    ConfirmDialog: () => null,
    useQuery: (await import('@tanstack/react-query')).useQuery,
    useI18n: () => ({ t: en }),
    usePluginI18n: () => (key: string) =>
      CANONICAL_GROUP_LOCALES.en[key.replace('canonical.', '') as keyof typeof CANONICAL_GROUP_LOCALES.en] ?? key,
    Button: (p: ComponentProps<'button'>) => <button {...p} />,
    Input: (p: ComponentProps<'input'>) => <input {...p} />,
    RowButton: (p: ComponentProps<'button'>) => <button type="button" {...p} />,
    host: {
      ...gateway.host,
      openWorkspace: openPluginWorkspace,
      requestProfile: captureGroupRequests(request).request,
      setWorkspaceTitle
    }
  }
})

import { registerCanonicalGroup } from './canonical-group-registry'
import { $groupChats } from './group-chat'
import { openGroupChat, renameGroupChat } from './group-chat-view'
import { closeGroupChatMainTab, groupChatMainTabs } from './group-panes'
import type { GroupChat } from './types'

const PREFIX = 'plugin-workspace:hermes-bots:group:'

/** The group chat tabs as the app's strip captions them, each with its content. */
function Tabs() {
  return useContributions('panes')
    .filter(pane => pane.id.startsWith(PREFIX))
    .map(pane => (
      <div key={pane.id}>
        <span data-testid="tab">{pane.title}</span>
        {pane.render && <ContribRender render={pane.render} />}
      </div>
    ))
}

const tabs = () => screen.queryAllByTestId('tab').map(tab => tab.textContent)
let uninstall = () => {}

beforeEach(() => {
  window.document.documentElement.dataset.hermesDesktopHost = 'browser'
  $layoutTree.set({ active: 'workspace', id: 'main', panes: ['workspace'], type: 'group' })
  uninstall = installBrowserTabTitle()
})

afterEach(() => {
  act(() => [...groupChatMainTabs.keys()].forEach(closeGroupChatMainTab))
  cleanup()
  uninstall()
  $groupChats.set({})
  $layoutTree.set(null)
  noteActiveTreeGroup(null)
  request.mockReset()
  delete window.document.documentElement.dataset.hermesDesktopHost
})

it('follows a rename of a gateway room made here and one made elsewhere', async () => {
  let name = 'Harbor crew'
  request.mockImplementation(async (_route, method, params) => {
    if (method === 'groups.rename') {
      name = params.name
    }

    return method === 'groups.log'
      ? { events: [] }
      : { driver_status: {}, room: { members: [], name, room_id: 'r1' } }
  })
  const key = registerCanonicalGroup({ connectionId: 'local', profile: 'default' }, { members: [], name, room_id: 'r1' })
  act(() => openGroupChat(key, 'key'))
  render(<Tabs />)
  await waitFor(() => expect([window.document.title, tabs()]).toEqual(['Harbor crew – Hermes', ['Harbor crew']]))

  fireEvent.click(await screen.findByRole('button', { name: 'Rename' }))
  fireEvent.change(screen.getByRole('textbox', { name: 'New name' }), { target: { value: 'Harbor team' } })
  fireEvent.click(screen.getByRole('button', { name: 'Save' }))
  await waitFor(() => expect([window.document.title, tabs()]).toEqual(['Harbor team – Hermes', ['Harbor team']]))

  // Another window or the agent: only the gateway knows, the open view reads it.
  name = 'Night shift'
  await waitFor(() => expect([window.document.title, tabs()]).toEqual(['Night shift – Hermes', ['Night shift']]), {
    timeout: 5_000
  })

  // Its row, clicked before the list was read again, still has the older name.
  act(() => openGroupChat(key, 'key'))
  await waitFor(() => expect([window.document.title, tabs()]).toEqual(['Night shift – Hermes', ['Night shift']]))
})

it('follows a rename of a room kept on this Desktop, made here and in another window', async () => {
  const room = { log: [], members: [], roomId: 'r2', watermarks: {} } as unknown as GroupChat
  $groupChats.set({ Crew: room })
  act(() => openGroupChat('Crew', 'name'))
  render(<Tabs />)
  await waitFor(() => expect([window.document.title, tabs()]).toEqual(['Crew – Hermes', ['Crew']]))

  await act(async () => void (await renameGroupChat('Crew', 'Team', [])))
  await waitFor(() => expect([window.document.title, tabs()]).toEqual(['Team – Hermes', ['Team']]))

  // What a synced rename does: the record moves to the new name.
  act(() => $groupChats.set({ Shift: room }))
  await waitFor(() => expect([window.document.title, tabs()]).toEqual(['Shift – Hermes', ['Shift']]))
})
