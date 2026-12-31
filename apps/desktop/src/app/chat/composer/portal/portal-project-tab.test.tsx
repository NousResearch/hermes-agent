// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { SessionViewProvider } from '@/app/chat/session-view'
import {
  applyFreshDraftWorkspace,
  settledFreshDraftCwd
} from '@/app/session/hooks/use-session-actions/fresh-draft-workspace'
import {
  buildSendSessionCreate,
  newChatProject,
  settlePendingProjectAfterCreate
} from '@/app/session/hooks/use-session-actions/pending-project-create'
import { I18nProvider } from '@/i18n'
import { resolveFreshDraftCwd } from '@/store/fresh-draft-cwd'
import { setInterfaceMode } from '@/store/interface-mode'
import { draftProjectSettled, releasePendingPortalProjectForFolder } from '@/store/portal-project-draft'
import {
  $pendingPortalProjectForNewChat,
  $portalAgentProjects,
  $portalCreateProjectDialog,
  armPortalProjectNewChat,
  clearPendingPortalProjectNewChat,
  deletePortalProject,
  type PortalProject,
  recordPortalBackendProjectSupport
} from '@/store/portal-projects'
import { patchLoadedSessionProjectId } from '@/store/portal-projects-sync'
import { $activeGatewayProfile, $newChatProfile } from '@/store/profile'
import { $messages, rotateFreshDraftKey, setCurrentCwd, setNewChatWorkspaceTarget } from '@/store/session'

import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '../scope'

import { applyDraftProject } from './draft-project'
import { PortalProjectTab } from './portal-project-tab'

const gateway = vi.hoisted(() => ({ file: vi.fn(), pick: vi.fn(), request: vi.fn() }))

vi.mock('@/api/sessions', async original => ({
  ...(await original<object>()),
  setSessionProjectMembershipRemote: gateway.file
}))

vi.mock('@/store/gateway', async original => ({
  ...(await original<object>()),
  requestGatewayForAgent: gateway.request
}))
vi.mock('@/store/projects', async original => ({
  ...(await original<object>()),
  pickProjectFolder: gateway.pick
}))

const OWNER = { connectionId: null, profile: 'default' }
const KEY = JSON.stringify([null, 'default'])
const project = (id: string, name: string, path: null | string): PortalProject => ({
  backend: true,
  createdAt: 1,
  folders: path ? [path] : [],
  id,
  name,
  path
})

const ROWS = [project('p_shop', 'Shop', '/work/shop'), project('p_docs', 'Docs', '/work/docs')]

const tab = () => screen.queryByRole('button', { name: /^Project for this chat/ })
const mount = () =>
  render(
    <I18nProvider configClient={null} initialLocale="en">
      <PortalProjectTab busy={false} disabled={false} guidedChat={false} loading={false} portal />
    </I18nProvider>
  )

const openMenu = () => {
  fireEvent.click(tab()!)

  return screen.getByPlaceholderText('Search projects')
}

// cmdk scrolls its highlighted row into view; jsdom has no layout.
Element.prototype.scrollIntoView ??= () => undefined

beforeEach(() => {
  setInterfaceMode('advanced')
  $activeGatewayProfile.set('default')
  $messages.set([])
  setCurrentCwd('')
  setNewChatWorkspaceTarget(null)
  clearPendingPortalProjectNewChat()
  $portalAgentProjects.set({
    [KEY]: { projects: ROWS, sessionProject: {} }
  })
  gateway.request
    .mockReset()
    .mockImplementation((_c, _p, method: string, params: { cwd?: string; name?: string; primary_path?: string }) =>
      Promise.resolve(
        method === 'config.get'
          ? { cwd: params.cwd, branch: 'main' }
          : method === 'projects.create'
            ? {
                project: {
                  id: 'p_new',
                  name: params.name,
                  primary_path: params.primary_path,
                  folders: [{ path: params.primary_path }],
                  created_at: 1
                }
              }
            : method === 'projects.list'
              ? {
                  projects: ROWS.map(row => ({
                    id: row.id,
                    name: row.name,
                    primary_path: row.path,
                    folders: [{ path: row.path }],
                    created_at: 1
                  }))
                }
              : {}
      )
    )
  gateway.pick.mockReset()
  gateway.file.mockReset().mockResolvedValue({ project_id: '' })
})

afterEach(() => {
  cleanup()
  setInterfaceMode('advanced')
})

it('is not in Simple mode, and leaves once the chat has a message', () => {
  setInterfaceMode('simple')
  const { unmount } = mount()
  expect(tab()).toBeNull()
  unmount()

  setInterfaceMode('advanced')
  mount()
  expect(tab()).not.toBeNull()
  act(() => $messages.set([{ id: 'm', parts: [], role: 'user' }] as never))
  expect(tab()).toBeNull()
})

it('files the next chat in the project a search and Enter picked, in its folder', async () => {
  mount()
  const search = openMenu()
  fireEvent.change(search, { target: { value: 'doc' } })
  fireEvent.keyDown(search, { key: 'Enter' })

  await waitFor(() => expect($pendingPortalProjectForNewChat.get()?.projectId).toBe('p_docs'))
  expect(resolveFreshDraftCwd()).toBe('/work/docs')
  expect(tab()!.textContent).toContain('Docs')
})

it('keeps the current project under Enter when the menu opens', () => {
  setNewChatWorkspaceTarget('/work/docs')
  mount()
  openMenu()

  expect(screen.getByRole('option', { selected: true }).textContent).toContain('Docs')
})

it('changes nothing when Enter follows an erased search', () => {
  setNewChatWorkspaceTarget('/work/docs')
  mount()
  const search = openMenu()
  fireEvent.change(search, { target: { value: 'sho' } })
  fireEvent.change(search, { target: { value: '' } })
  fireEvent.keyDown(search, { key: 'Enter' })

  expect($pendingPortalProjectForNewChat.get()).toBeNull()
  expect(resolveFreshDraftCwd()).toBe('/work/docs')
})

it('changes nothing when the folder picker is cancelled', async () => {
  gateway.pick.mockResolvedValue(null)
  mount()
  openMenu()
  fireEvent.click(screen.getByText('Open a folder…'))
  await waitFor(() => expect(gateway.pick).toHaveBeenCalledWith(OWNER))

  expect(gateway.request.mock.calls.some(call => call[2] === 'projects.create')).toBe(false)
  expect($pendingPortalProjectForNewChat.get()).toBeNull()
  expect(resolveFreshDraftCwd()).toBe('')
})

it('opens a folder as its existing project, and makes one only when none holds it', async () => {
  gateway.pick.mockResolvedValue('/work/shop/api')
  mount()
  openMenu()
  fireEvent.click(screen.getByText('Open a folder…'))
  await waitFor(() => expect($pendingPortalProjectForNewChat.get()?.projectId).toBe('p_shop'))
  expect(resolveFreshDraftCwd()).toBe('/work/shop/api')
  expect(gateway.request.mock.calls.some(call => call[2] === 'projects.create')).toBe(false)

  gateway.pick.mockResolvedValue('/else/docs')
  openMenu()
  fireEvent.click(screen.getByText('Open a folder…'))
  await waitFor(() => expect($pendingPortalProjectForNewChat.get()?.projectId).toBe('p_new'))
  // A second "docs" says which one it is.
  expect(gateway.request).toHaveBeenCalledWith(
    null,
    'default',
    'projects.create',
    expect.objectContaining({ name: 'docs (else)', primary_path: '/else/docs' }),
    expect.anything(),
    undefined,
    expect.anything()
  )
})

it('drops a folder that was picked after its chat was sent', async () => {
  let answer: (path: string) => void = () => undefined
  gateway.pick.mockReturnValue(new Promise(resolve => (answer = resolve)))
  mount()
  openMenu()
  fireEvent.click(screen.getByText('Open a folder…'))
  act(() => $messages.set([{ id: 'm', parts: [], role: 'user' }] as never))
  await act(async () => answer('/work/shop'))

  expect($pendingPortalProjectForNewChat.get()).toBeNull()
})

it('hands the typed name to the new-project dialog and files the chat in what it creates', async () => {
  mount()
  const search = openMenu()
  fireEvent.change(search, { target: { value: 'Launch' } })
  fireEvent.keyDown(search, { key: 'Enter' })

  const request = $portalCreateProjectDialog.get()!
  expect(request).toMatchObject({ name: 'Launch', owner: OWNER })
  const made = project('p_launch', 'Launch', '/work/launch')
  await act(async () => request.onCreated!(made))
  expect($pendingPortalProjectForNewChat.get()?.projectId).toBe('p_launch')
  expect(resolveFreshDraftCwd()).toBe('/work/launch')
})

it('forgets the chosen project when it is deleted, or another project’s folder is chosen elsewhere', async () => {
  mount()
  const pick = async (name: string) => {
    openMenu()
    fireEvent.click(screen.getByText(name))
    await waitFor(() => expect($pendingPortalProjectForNewChat.get()).not.toBeNull())
  }

  await pick('Shop')
  act(() => releasePendingPortalProjectForFolder(OWNER, '/work/docs'))
  expect($pendingPortalProjectForNewChat.get()).toBeNull()

  await pick('Docs')
  act(() => deletePortalProject(OWNER, 'p_docs'))
  expect($pendingPortalProjectForNewChat.get()).toBeNull()
})

const mountTab = (storedId: string) =>
  render(
    <I18nProvider configClient={null} initialLocale="en">
      <SessionViewProvider
        value={
          {
            $cwd: atom('/home/me'),
            $messagesEmpty: atom(true),
            $runtimeId: atom('rt'),
            $storedId: atom(storedId)
          } as never
        }
      >
        <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, profile: 'default', target: `tile:${storedId}` }}>
          <PortalProjectTab busy={false} disabled={false} guidedChat={false} loading={false} portal />
        </ComposerScopeProvider>
      </SessionViewProvider>
    </I18nProvider>
  )

it('shows the project an unsent tab was created in, and No project takes it out', async () => {
  recordPortalBackendProjectSupport(OWNER, true)
  // The sidebar's New chat in a project: filed by its create, and in no session list until it is sent.
  patchLoadedSessionProjectId(OWNER, 'tab-1', 'p_docs')
  mountTab('tab-1')
  expect(tab()!.textContent).toContain('Docs')

  openMenu()
  fireEvent.click(screen.getByText('No project'))
  await waitFor(() => expect(gateway.file).toHaveBeenCalledWith('tab-1', { state: 'detached' }, expect.anything()))
  await waitFor(() => expect(tab()!.textContent).not.toContain('Docs'))
})

it('leaves an unsent tab in the subfolder chosen when an older gateway files by folder', async () => {
  recordPortalBackendProjectSupport(OWNER, false)
  await applyDraftProject({ owner: OWNER, runtimeId: 'rt', storedId: 'tab-2' }, ROWS[0], '/work/shop/api')

  const moves = gateway.request.mock.calls.filter(call => call[2] === 'session.workspace.move')
  expect(moves.at(-1)![3]).toMatchObject({ cwd: '/work/shop/api', session_key: 'tab-2' })
})

it('hands a filed tab to its new project’s "+", and back to New chat once it has none', async () => {
  recordPortalBackendProjectSupport(OWNER, true)
  const chat = { owner: OWNER, runtimeId: 'rt', storedId: 'tab-3' }

  await applyDraftProject(chat, ROWS[0])
  expect(newChatProject('tab-3')).toBe('p_shop')

  await applyDraftProject(chat, null)
  expect(newChatProject('tab-3')).toBeUndefined()
})

it('forgets a choice when the next new chat starts, and keeps a project’s own +', async () => {
  await applyDraftProject({ owner: OWNER }, ROWS[1])
  applyFreshDraftWorkspace({})
  expect($pendingPortalProjectForNewChat.get()).toBeNull()

  armPortalProjectNewChat(OWNER, 'p_docs', [])
  applyFreshDraftWorkspace({ workspaceTarget: '/work/docs' })
  expect($pendingPortalProjectForNewChat.get()?.projectId).toBe('p_docs')
})

const pickFolder = () => {
  openMenu()
  fireEvent.click(screen.getByText('Open a folder…'))
}

/** Hold one gateway method until `release`; everything else answers as usual. */
const holdMethod = (held: string) => {
  const answer = gateway.request.getMockImplementation()!
  let release = () => undefined as void
  const gate = new Promise<void>(resolve => (release = resolve))
  gateway.request.mockImplementation(async (...args: unknown[]) => {
    if (args[2] === held) {
      await gate
    }

    return answer(...args)
  })

  return () => act(async () => release())
}

it('holds main’s first send until the project being created for it exists', async () => {
  const release = holdMethod('projects.create')
  gateway.pick.mockResolvedValue('/else/site')
  mount()
  pickFolder()
  await waitFor(() => expect(gateway.request.mock.calls.some(call => call[2] === 'projects.create')).toBe(true))

  const cwd = settledFreshDraftCwd()
  // Sending shows the message at once, which takes the tab away.
  act(() => $messages.set([{ id: 'm', parts: [], role: 'user' }] as never))
  await release()

  expect(await cwd).toBe('/else/site')
  expect($pendingPortalProjectForNewChat.get()?.projectId).toBe('p_new')
})

it('holds a tab’s send while the tab is moving', async () => {
  recordPortalBackendProjectSupport(OWNER, true)
  const release = holdMethod('session.workspace.move')
  mountTab('tab-4')
  openMenu()
  fireEvent.click(screen.getByRole('option', { name: /^Docs/ }))
  await waitFor(() => expect(draftProjectSettled('rt')).toBeDefined())

  await release()
  await waitFor(() => expect(draftProjectSettled('rt')).toBeUndefined())
  expect(newChatProject('tab-4')).toBe('p_docs')
})

it('leaves the next draft alone when /new comes before the answer', async () => {
  let answer: (path: string) => void = () => undefined
  gateway.pick.mockReturnValueOnce(new Promise(resolve => (answer = resolve)))
  mount()
  pickFolder()
  act(() => void rotateFreshDraftKey())
  await act(async () => answer('/work/shop'))
  expect($pendingPortalProjectForNewChat.get()).toBeNull()

  const release = holdMethod('projects.create')
  gateway.pick.mockResolvedValue('/else/site')
  pickFolder()
  await waitFor(() => expect(gateway.request.mock.calls.some(call => call[2] === 'projects.create')).toBe(true))
  act(() => void rotateFreshDraftKey())
  await release()
  expect($pendingPortalProjectForNewChat.get()).toBeNull()
  expect(resolveFreshDraftCwd()).toBe('')
})

it('drops the folder when the draft is handed to another agent', async () => {
  await applyDraftProject({ owner: OWNER }, ROWS[0])
  expect(await settledFreshDraftCwd()).toBe('/work/shop')

  $newChatProfile.set('other')
  expect(await settledFreshDraftCwd()).toBe('')
  expect($pendingPortalProjectForNewChat.get()).toBeNull()
  $newChatProfile.set(null)
})

it('waits for a new agent’s project list before calling a folder unclaimed', async () => {
  $portalAgentProjects.set({})
  gateway.pick.mockResolvedValue('/work/shop')
  mount()
  pickFolder()
  await waitFor(() => expect($pendingPortalProjectForNewChat.get()?.projectId).toBe('p_shop'))
  expect(gateway.request.mock.calls.some(call => call[2] === 'projects.create')).toBe(false)
})

it('writes No project on the chat main creates, so the default folder cannot file it', async () => {
  recordPortalBackendProjectSupport(OWNER, true)
  await applyDraftProject({ owner: OWNER }, ROWS[0])
  await applyDraftProject({ owner: OWNER }, null)

  const { params, pendingProject } = await buildSendSessionCreate('', null, 'default', false, 'req')
  expect(params).not.toHaveProperty('project_id')
  // The send awaits this, so the write is in before the first turn starts.
  await settlePendingProjectAfterCreate(pendingProject, 'made-1')
  expect(gateway.file).toHaveBeenCalledWith('made-1', { state: 'detached' }, expect.anything())

  // A folder chosen afterwards in the status bar is the newer word.
  releasePendingPortalProjectForFolder(OWNER, '/work/docs')
  const later = await buildSendSessionCreate('/work/docs', null, 'default', false, 'req-2')
  expect(later.pendingProject.detach).toBe(false)
})
