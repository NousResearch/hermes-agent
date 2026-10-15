/**
 * New Bot writes nothing until Create. Two contracts hang off that:
 *
 *  - Capabilities are staged checklists (skills, tools, MCP, catalog plugins);
 *    Create sends the one `profiles.create`, then applies the picks and runs
 *    the installs that need the profile, on the machine Create used.
 *  - `reset()` has to restore the SAME clone source the dialog mounted with.
 *    It restored '__none__' instead: the first open cloned the main profile,
 *    every later open after a create or cancel silently started fresh.
 */

import { act, cleanup, fireEvent, screen, waitFor } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import { controlUnder, createAgentHarness } from './create-agent-test-utils'
import { translateBots } from './i18n-test-helper'

const mocks = await vi.hoisted(async () => (await import('./create-agent-test-utils')).createMocks())

vi.mock('@hermes/plugin-sdk', async importOriginal =>
  (await import('./create-agent-test-utils')).sdkMock(await importOriginal(), mocks, () => translateBots)
)
vi.mock('./canonical-chat', () => ({ createCanonicalChat: mocks.createCanonicalChat }))
vi.mock('./profile-ops', () => ({ deleteBot: mocks.deleteBot }))
vi.mock('./data', async importOriginal => ({ ...(await importOriginal<object>()), saveBotMeta: mocks.saveBotMeta }))

const { createCalls, renderDialog } = createAgentHarness(mocks)

describe('materializing the draft profile', () => {
  it.each([
    ['小助手', 'u5c0f-u52a9-u624b'],
    ['test机器人', 'test-u673a-u5668-u4eba']
  ])('creates %s with an ASCII profile id and retains the display name', async (enteredName, profileName) => {
    await renderDialog(true)

    fireEvent.change(screen.getByPlaceholderText('inbox-triage'), {
      target: { value: enteredName }
    })

    const create = screen.getByRole('button', { name: translateBots('editor.createBot') })

    expect((create as HTMLButtonElement).disabled).toBe(false)
    fireEvent.click(create)

    await waitFor(() => expect(createCalls()).toHaveLength(1))
    expect(createCalls()[0][1]).toMatchObject({
      description: enteredName,
      name: profileName
    })
    expect(mocks.saveBotMeta).toHaveBeenCalledWith(profileName, expect.objectContaining({ title: enteredName }))
    await waitFor(() => expect(mocks.createCanonicalChat).toHaveBeenCalledWith(profileName, { kickoff: true }))
  })

  it('stores the role beside the title and leaves the generated description alone', async () => {
    await renderDialog(true)

    fireEvent.change(screen.getByPlaceholderText('Inbox Triage'), { target: { value: 'Scout' } })
    fireEvent.change(screen.getByPlaceholderText('e.g. Deep Research'), { target: { value: '  Deep   Research ' } })
    fireEvent.click(screen.getByRole('button', { name: 'Create bot' }))

    await waitFor(() => expect(createCalls()).toHaveLength(1))
    // The title→description concat is unchanged: the role is a separate ui_meta field.
    expect(createCalls()[0][1]).toMatchObject({ description: 'Scout', name: 'inbox-triage' })
    expect(mocks.saveBotMeta).toHaveBeenCalledWith(
      'inbox-triage',
      expect.objectContaining({ role: 'Deep Research', title: 'Scout' })
    )
  })

  it('writes no role key when none was entered', async () => {
    await renderDialog(true)
    fireEvent.click(screen.getByRole('button', { name: 'Create bot' }))

    await waitFor(() => expect(mocks.saveBotMeta).toHaveBeenCalled())
    expect(mocks.saveBotMeta.mock.calls[0][1]).not.toHaveProperty('role')
  })

  // Teknium's ruling: nothing is written until Create. Opening Capabilities
  // shows staged checklists; Create makes the profile once, then applies them.
  it('opening Capabilities writes nothing; Create makes the profile, then applies its staged picks and installs', async () => {
    const base = mocks.request.getMockImplementation()!
    mocks.request.mockImplementation(async (method: string, params?: any) =>
      method === 'profiles.describe'
        ? { mcp_servers: [], skills: [{ enabled: true, name: 'arxiv' }], toolsets: [] }
        : method === 'plugins.manage' && params?.action === 'onboarding'
          ? {
              onboarding: [
                { name: 'notes-app', title: 'Notes' },
                { name: 'broken-app', title: 'Broken' }
              ]
            }
          : method === 'plugins.manage' && params?.catalog_name === 'broken-app'
            ? Promise.reject(new Error('clone failed'))
            : base(method, params)
    )
    await renderDialog(true)

    fireEvent.click(screen.getByRole('button', { name: 'Capabilities' }))
    fireEvent.click(await screen.findByRole('checkbox', { name: 'arxiv' }))
    fireEvent.click(screen.getByRole('button', { name: translateBots('editor.plugins') }))
    fireEvent.click(await screen.findByRole('checkbox', { name: 'notes-app' }))
    fireEvent.click(screen.getByRole('checkbox', { name: 'broken-app' }))
    await new Promise(resolve => setTimeout(resolve, 1000))

    const writes = () =>
      mocks.request.mock.calls.filter(
        ([method, params]) =>
          method === 'profiles.create' ||
          method === 'profiles.configure' ||
          (method === 'plugins.manage' && params?.action === 'install')
      )

    expect(writes()).toEqual([])

    fireEvent.click(screen.getByRole('button', { name: translateBots('editor.createBot') }))

    await waitFor(() => expect(mocks.createCanonicalChat).toHaveBeenCalledWith('inbox-triage', { kickoff: true }))
    // Create first, then the staged picks onto THAT profile, then the installs that need it.
    expect(writes().map(([method, params]) => [method, params.catalog_name ?? params.name])).toEqual([
      ['profiles.create', 'inbox-triage'],
      ['profiles.configure', 'inbox-triage'],
      ['plugins.manage', 'notes-app'],
      ['plugins.manage', 'broken-app']
    ])
    expect(writes()[1][1]).toMatchObject({ disabled_skills: ['arxiv'] })
    expect(writes()[2][1]).toMatchObject({ action: 'install', profile: 'inbox-triage' })
    // A failed install is a warning on the agent that now exists, not a failed Create.
    expect(mocks.notify).toHaveBeenCalledWith(
      expect.objectContaining({ kind: 'warning', message: expect.stringContaining('broken-app'), persistent: true })
    )
    expect(mocks.skillsView).toEqual([])
  })

  it('creates nothing when a name is typed AFTER the Capabilities tab was opened nameless, and Create uses it', async () => {
    await renderDialog(true)
    fireEvent.change(screen.getByPlaceholderText('inbox-triage'), { target: { value: '' } })
    fireEvent.click(screen.getByRole('button', { name: 'Capabilities' }))

    fireEvent.change(screen.getByPlaceholderText('inbox-triage'), { target: { value: 'late' } })
    fireEvent.change(screen.getByPlaceholderText('inbox-triage'), { target: { value: 'late-name' } })
    fireEvent.change(screen.getByPlaceholderText('Inbox Triage'), { target: { value: 'Late Title' } })
    await new Promise(resolve => setTimeout(resolve, 1000))
    expect(createCalls()).toHaveLength(0)

    fireEvent.click(screen.getByRole('button', { name: translateBots('editor.createBot') }))
    await waitFor(() => expect(createCalls()).toHaveLength(1))
    expect(createCalls()[0][1]).toMatchObject({ description: 'Late Title', name: 'late-name' })
  })

  it('honours a remote target at Create: the profile and its installs land on THAT machine', async () => {
    mocks.connections.mockResolvedValue([
      { id: 'local', label: 'This Mac' },
      { id: 'studio', label: 'Studio' }
    ])
    mocks.requestProfile.mockImplementation(async (_route, method, params?: any) =>
      method === 'plugins.manage' && params?.action === 'onboarding' ? { onboarding: [{ name: 'notes-app' }] } : {}
    )

    await renderDialog(true)

    // "Create on" only exists on a multi-connection desktop.
    await screen.findByText('Create on')
    fireEvent.click(controlUnder('Create on'))
    fireEvent.click(await screen.findByRole('option', { name: 'Studio' }))
    fireEvent.click(screen.getByRole('button', { name: 'Capabilities' }))
    fireEvent.click(screen.getByRole('button', { name: translateBots('editor.plugins') }))
    fireEvent.click(await screen.findByRole('checkbox', { name: 'notes-app' }))
    await new Promise(resolve => setTimeout(resolve, 1000))

    const studioCalls = () =>
      mocks.requestProfile.mock.calls.filter(([route]) => (route as any).connectionId === 'studio')

    expect(studioCalls().map(([, method]) => method)).not.toContain('profiles.create')

    fireEvent.click(screen.getByRole('button', { name: translateBots('editor.createBot') }))

    // The create lands on THAT machine's backend — no gateway switch, and the
    // clone source is the remote's own default (a local profile name the
    // remote box does not have would fail there).
    await waitFor(() =>
      expect(mocks.requestProfile).toHaveBeenCalledWith(
        expect.objectContaining({ connectionId: 'studio' }),
        'plugins.manage',
        expect.objectContaining({ action: 'install', catalog_name: 'notes-app', profile: 'inbox-triage' }),
        expect.any(Number)
      )
    )
    expect(studioCalls().filter(([, method]) => method === 'profiles.create')).toEqual([
      [expect.anything(), 'profiles.create', expect.objectContaining({ clone_from: 'default', name: 'inbox-triage' })]
    ])
    expect(createCalls()).toHaveLength(0)
  })

  it('lets a remote-target Bot start fresh instead of forcing a clone of the target default', async () => {
    mocks.connections.mockResolvedValue([
      { id: 'local', label: 'This Mac' },
      { id: 'studio', label: 'Studio' }
    ])

    await renderDialog(true)

    await screen.findByText('Create on')
    fireEvent.click(controlUnder('Create on'))
    fireEvent.click(await screen.findByRole('option', { name: 'Studio' }))

    // The picker stays live for a remote target and offers only what exists
    // on THAT machine: fresh, or its own default — never a local roster name.
    const cloneFrom = controlUnder(translateBots('editor.cloneFromOn', 'Studio'))

    expect(cloneFrom.getAttribute('data-disabled')).toBeNull()
    fireEvent.click(cloneFrom)
    expect(screen.getAllByRole('option').map(option => option.textContent)).toEqual([
      translateBots('editor.freshProfile'),
      'default'
    ])
    fireEvent.click(screen.getByRole('option', { name: translateBots('editor.freshProfile') }))

    fireEvent.click(screen.getByRole('button', { name: translateBots('editor.createBot') }))

    await waitFor(() =>
      expect(mocks.requestProfile).toHaveBeenCalledWith(
        expect.objectContaining({ connectionId: 'studio' }),
        'profiles.create',
        expect.objectContaining({ clone_from: null, name: 'inbox-triage' })
      )
    )
  })

  it('shares one pending catalog read across doors, so a late reply cannot reset picks made meanwhile', async () => {
    const base = mocks.request.getMockImplementation()!
    const replies: (() => void)[] = []
    mocks.request.mockImplementation((method: string, params?: unknown) =>
      method === 'profiles.describe'
        ? new Promise(resolve => {
            replies.push(() => resolve({ mcp_servers: [], skills: [{ enabled: true, name: 'arxiv' }], toolsets: [] }))
          })
        : base(method, params)
    )
    // renderDialog opens Advanced (the first door); the Skills tab is the second.
    await renderDialog(false)
    fireEvent.click(screen.getByRole('button', { name: 'Skills' }))
    await new Promise(resolve => setTimeout(resolve, 50))

    expect(replies).toHaveLength(1)
    await act(async () => replies[0]())
    fireEvent.click(await screen.findByRole('checkbox', { name: 'arxiv' }))
    fireEvent.click(screen.getByRole('button', { name: translateBots('editor.createBot') }))

    await waitFor(() =>
      expect(mocks.request).toHaveBeenCalledWith('profiles.configure', expect.objectContaining({ disabled_skills: ['arxiv'] }))
    )
  })

  it('lists the clone source servers on the staged MCP tab without minting a draft or reading a catalog', async () => {
    // Older builds keep the staged MCP tab: it shows what the clone source has configured, nothing to install.
    await renderDialog(false)

    fireEvent.click(screen.getByRole('button', { name: 'MCP' }))

    expect(await screen.findByText('linear')).toBeTruthy()
    expect(screen.queryByRole('button', { name: /Set up/ })).toBeNull()
    expect(mocks.request.mock.calls.map(([method]) => method)).not.toContain('mcp.catalog')
    expect(createCalls()).toHaveLength(0)
  })
})

// A create never lands on a live name, so a folder or startup profile stored
// under the new bot's name was left by a deleted profile. Bot Mode creates
// through its own RPC, so it has to drop them the way the profile dialog does.
describe('leftover prefs under the new bot name', () => {
  it('drops them once the create succeeded', async () => {
    let created = false
    const base = mocks.request.getMockImplementation()!
    mocks.request.mockImplementation(async (method: string, params?: unknown) => {
      if (method === 'profiles.create') {
        created = true
      }

      return base(method, params)
    })
    mocks.dropLeftoverProfilePrefs.mockImplementationOnce(() => expect(created).toBe(true))

    await renderDialog(true)
    fireEvent.click(screen.getByRole('button', { name: translateBots('editor.createBot') }))

    await waitFor(() => expect(mocks.createCanonicalChat).toHaveBeenCalledWith('inbox-triage', { kickoff: true }))
    expect(mocks.dropLeftoverProfilePrefs.mock.calls).toEqual([['inbox-triage', null]])
  })

  it('names the machine a remote bot was created on', async () => {
    mocks.connections.mockResolvedValue([
      { id: 'local', label: 'This Mac' },
      { id: 'studio', label: 'Studio' }
    ])

    await renderDialog(true)
    await screen.findByText('Create on')
    fireEvent.click(controlUnder('Create on'))
    fireEvent.click(await screen.findByRole('option', { name: 'Studio' }))
    fireEvent.click(screen.getByRole('button', { name: translateBots('editor.createBot') }))

    await waitFor(() => expect(mocks.dropLeftoverProfilePrefs).toHaveBeenCalled())
    expect(mocks.dropLeftoverProfilePrefs.mock.calls).toEqual([['inbox-triage', 'studio']])
  })

  it('keeps them when the create fails', async () => {
    const base = mocks.request.getMockImplementation()!
    mocks.request.mockImplementation(async (method: string, params?: unknown) => {
      if (method === 'profiles.create') {
        throw new Error('disk full')
      }

      return base(method, params)
    })

    await renderDialog(true)
    fireEvent.click(screen.getByRole('button', { name: translateBots('editor.createBot') }))

    await waitFor(() => expect(createCalls()).toHaveLength(1))
    await new Promise(resolve => setTimeout(resolve, 50))
    expect(mocks.dropLeftoverProfilePrefs).not.toHaveBeenCalled()
  })
})

// #141623 asked that backing out of New Bot leave nothing behind. With
// nothing written before Create (Teknium's ruling) that holds by construction:
// cancelling after opening Capabilities, on either machine, sends no create and
// so has nothing to delete.
describe('cancelling New Bot', () => {
  it('writes nothing after Capabilities was opened, including after a "Create on" move', async () => {
    mocks.connections.mockResolvedValue([
      { id: 'local', label: 'This Mac' },
      { id: 'studio', label: 'Studio' }
    ])

    await renderDialog(true)
    await screen.findByText('Create on')
    fireEvent.click(screen.getByRole('button', { name: 'Capabilities' }))
    await new Promise(resolve => setTimeout(resolve, 1000))
    fireEvent.click(controlUnder('Create on'))
    fireEvent.click(await screen.findByRole('option', { name: 'Studio' }))
    fireEvent.click(screen.getByRole('button', { name: 'Capabilities' }))
    await new Promise(resolve => setTimeout(resolve, 1000))
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    await new Promise(resolve => setTimeout(resolve, 50))

    const methods = [
      ...mocks.request.mock.calls.map(([method]) => method),
      ...mocks.requestProfile.mock.calls.map(([, method]) => method)
    ]

    expect(methods).not.toContain('profiles.create')
    expect(methods).not.toContain('cli.exec')
    expect(mocks.deleteBot).not.toHaveBeenCalled()
  })

  // The draft exists once profiles.create returns, but the flight still awaits
  // the capability configure. The dialog going away in that window deletes the
  // draft; the flight must not then record bot meta for it. (Cancel is disabled
  // while Create runs.)
  it('writes no bot meta for a draft abandoned (unmount) while its configure is pending', async () => {
    const base = mocks.request.getMockImplementation()!
    let finishConfigure!: () => void
    mocks.request.mockImplementation((method: string, params?: unknown) =>
      method === 'profiles.describe'
        ? Promise.resolve({ mcp_servers: [], skills: [{ enabled: true, name: 'arxiv' }], toolsets: [] })
        : method === 'profiles.configure'
          ? new Promise(resolve => {
              finishConfigure = () => resolve({})
            })
          : base(method, params)
    )

    // The staged tabs are where a capability pick (and so a configure) is made
    // before the profile exists; Create mints the draft.
    await renderDialog(false)
    fireEvent.click(screen.getByRole('button', { name: 'Skills' }))
    fireEvent.click(await screen.findByRole('checkbox', { name: 'arxiv' }))
    fireEvent.click(screen.getByRole('button', { name: translateBots('editor.createBot') }))
    await waitFor(() => expect(mocks.request).toHaveBeenCalledWith('profiles.configure', expect.anything()))

    cleanup()
    finishConfigure()
    await new Promise(resolve => setTimeout(resolve, 50))

    expect(mocks.saveBotMeta).not.toHaveBeenCalled()
  })
})

describe('provider readiness before the intro turn', () => {
  const notReady = { error: 'No usable credentials found for openrouter.', ok: false }

  it('keeps the bot, skips the intro, and offers model setup when its provider is not ready', async () => {
    const base = mocks.request.getMockImplementation()!
    mocks.request.mockImplementation(async (method: string, params?: unknown) =>
      method === 'setup.runtime_check' ? notReady : base(method, params)
    )
    const onConfigureModel = vi.fn()

    await renderDialog(true, onConfigureModel)
    fireEvent.click(screen.getByRole('button', { name: translateBots('editor.createBot') }))

    await waitFor(() => expect(mocks.createCanonicalChat).toHaveBeenCalledWith('inbox-triage', { kickoff: false }))
    expect(mocks.request).toHaveBeenCalledWith('setup.runtime_check', { profile: 'inbox-triage' })
    expect(createCalls()).toHaveLength(1)

    const toast = mocks.notify.mock.calls.at(-1)![0]

    expect(toast).toMatchObject({
      detail: notReady.error,
      kind: 'warning'
    })
    toast.action.onClick()
    expect(onConfigureModel).toHaveBeenCalledWith(expect.objectContaining({ name: 'inbox-triage' }))
  })

  it('runs the intro when the provider check passes', async () => {
    const base = mocks.request.getMockImplementation()!
    mocks.request.mockImplementation(async (method: string, params?: unknown) =>
      method === 'setup.runtime_check' ? { ok: true } : base(method, params)
    )

    await renderDialog(true)
    fireEvent.click(screen.getByRole('button', { name: translateBots('editor.createBot') }))

    await waitFor(() => expect(mocks.createCanonicalChat).toHaveBeenCalledWith('inbox-triage', { kickoff: true }))
    expect(mocks.notify).toHaveBeenLastCalledWith(expect.objectContaining({ kind: 'success' }))
  })

  it('checks a remote bot on its own machine and warns without an editor shortcut', async () => {
    mocks.connections.mockResolvedValue([
      { id: 'local', label: 'This Mac' },
      { id: 'studio', label: 'Studio' }
    ])
    mocks.requestProfile.mockImplementation(async () => notReady)

    await renderDialog(true, vi.fn())
    await screen.findByText('Create on')
    fireEvent.click(controlUnder('Create on'))
    fireEvent.click(await screen.findByRole('option', { name: 'Studio' }))
    fireEvent.click(screen.getByRole('button', { name: translateBots('editor.createBot') }))

    await waitFor(() =>
      expect(mocks.notify).toHaveBeenLastCalledWith(
        expect.objectContaining({ kind: 'warning' })
      )
    )
    expect(mocks.requestProfile).toHaveBeenCalledWith(
      expect.objectContaining({ connectionId: 'studio' }),
      'setup.runtime_check',
      { profile: 'inbox-triage' }
    )
    expect(mocks.notify.mock.calls.at(-1)![0].action).toBeUndefined()
    expect(mocks.request).not.toHaveBeenCalledWith('setup.runtime_check', expect.anything())
  })
})

describe('the clone-from default', () => {
  it('regression: reset restores the mounted default, not "fresh profile"', async () => {
    await renderDialog(true)

    // `labeled()` renders a bare <label>, so the trigger is found by position.
    const cloneFrom = () =>
      screen.getByText(translateBots('editor.cloneFrom')).parentElement!.querySelector('[role="combobox"]') as HTMLElement

    expect(cloneFrom().textContent).toBe('default')

    fireEvent.click(cloneFrom())
    fireEvent.click(await screen.findByRole('option', { name: translateBots('editor.freshProfile') }))

    fireEvent.click(screen.getByRole('button', { name: translateBots('editor.createBot') }))
    await waitFor(() => expect(mocks.createCanonicalChat).toHaveBeenCalled())

    // Second open: the picker must read `default` again, or every agent after
    // the first silently starts from a bare profile.
    fireEvent.click(screen.getByRole('button', { name: /Advanced/ }))
    expect(cloneFrom().textContent).toBe('default')
  })
})
