/**
 * The bot row's two side effects: pre-warming and opening.
 *
 * Pre-warm is per-row and hover-scoped. Warming the whole roster on paint
 * spun up every profile backend the moment the Bots rail rendered, so the row
 * warms exactly one bot and only once a pointer is actually over it — and a
 * source-scoped row pre-dials its OWN source rather than the active gateway.
 *
 * Opening is delegated whole: the row hands its exact roster row to
 * openRosterBot and does nothing else. It never activates a connection
 * itself, which is what keeps a remote row from resolving into the same-named
 * local bot.
 *
 * Ported from tests/profile-prewarm.test.mjs, which sliced BotRow out of the
 * old plugin.js bundle and rendered it against a hand-built jsx stub.
 */

import type * as HermesSdk from '@hermes/plugin-sdk'
import { act, fireEvent, render, screen } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { BotRow, GroupRow } from './bot-row'
import { $botMeta, botMetaKey } from './data'
import { $groupChats } from './group-chat'
import { translateBotsIn } from './i18n-test-helper'
import type * as ScreenOpen from './screen-open'
import type { RosterRow } from './types'

const {
  ensureAgent,
  ensureBotMetadata,
  notify,
  notifyError,
  openRosterBot,
  requestProfile,
  toggleBotScreenAutoOpen,
  warmAgent,
  warmProfile
} = vi.hoisted(() => ({
  ensureAgent: vi.fn(),
  ensureBotMetadata: vi.fn(),
  notify: vi.fn(),
  notifyError: vi.fn(),
  openRosterBot: vi.fn(),
  requestProfile: vi.fn(),
  toggleBotScreenAutoOpen: vi.fn(),
  warmAgent: vi.fn(),
  warmProfile: vi.fn()
}))

vi.mock('@hermes/plugin-sdk', async importOriginal => {
  const sdk = await importOriginal<typeof HermesSdk>()

  return {
    ...sdk,
    host: { ...sdk.host, ensureAgent, notify, notifyError, requestProfile, warmAgent, warmProfile },
    // The plugin bundle normally lands via `ctx.i18n.register` at load, so
    // without this every localized label in the row renders empty.
    usePluginI18n: () => translateBotsIn('en')
  }
})

vi.mock('./canonical-chat', () => ({
  ensureBotMetadata,
  ensureBotProfile: vi.fn(async (bot: unknown) => bot),
  notifyBotOpenFailure: vi.fn(),
  openBotCanonicalChat: vi.fn(),
  prepareBotSource: vi.fn(),
  PROFILE_SESSION_LIST_LIMIT: 200
}))

vi.mock('./roster-actions', () => ({ openRosterBot }))

vi.mock('./screen-open', async importOriginal => {
  const actual = await importOriginal<typeof ScreenOpen>()
  toggleBotScreenAutoOpen.mockImplementation((bot: RosterRow) => actual.toggleBotScreenAutoOpen(bot))

  return { ...actual, toggleBotScreenAutoOpen }
})

const noop = () => undefined

function renderRow(bot: RosterRow) {
  render(<BotRow bot={bot} onDelete={noop} onEdit={noop} onGroup={noop} onNewSection={noop} />)

  return screen.getByRole('button')
}

beforeEach(() => {
  vi.clearAllMocks()
  $botMeta.set({})
  ensureBotMetadata.mockResolvedValue({ pinned: true })
  openRosterBot.mockResolvedValue(true)
  // A save reads the bot's server namespace (profiles.list) before writing it.
  requestProfile.mockImplementation(async (_route: unknown, method: string) =>
    method === 'profiles.list' ? { profiles: [{ name: 'backend-worker' }] } : {}
  )
})

describe('group-turn presence', () => {
  it('updates only the exact member face and clears it when the room stops', () => {
    const local: RosterRow = { name: 'default', connectionId: 'local' }
    const remote: RosterRow = { name: 'default', connectionId: 'remote', remoteSource: true }

    const { container } = render(
      <>
        {[local, remote].map(bot => (
          <BotRow bot={bot} key={bot.connectionId} onDelete={noop} onEdit={noop} onGroup={noop} onNewSection={noop} />
        ))}
      </>
    )

    const moods = () => [...container.querySelectorAll('[data-hb-mood]')].map(el => el.getAttribute('data-hb-mood'))
    act(() => $groupChats.set({ Room: { log: [], watermarks: {}, running: true, turn: remote } }))
    expect(moods()).toEqual(['idle', 'think'])
    act(() => $groupChats.set({ Room: { log: [], watermarks: {}, running: true, turn: local } }))
    expect(moods()).toEqual(['think', 'idle'])
    act(() => $groupChats.set({}))
    expect(moods()).toEqual(['idle', 'idle'])
  })
})

describe('pre-warm is hover-scoped, never roster-wide', () => {
  it('warms nothing on paint and exactly the hovered bot on pointer entry', async () => {
    const row = renderRow({ name: 'alpha' } as RosterRow)

    expect(warmProfile).not.toHaveBeenCalled()

    fireEvent.pointerEnter(row)

    expect(warmProfile.mock.calls).toEqual([['alpha']])
    expect(warmAgent).not.toHaveBeenCalled()
  })

  it('pre-dials a source-scoped row on its own source', async () => {
    const row = renderRow({
      connectionId: 'work',
      connectionLabel: 'Work',
      name: 'research',
      remoteSource: true,
      sourceScoped: true
    } as RosterRow)

    fireEvent.pointerEnter(row)

    expect(warmAgent.mock.calls).toEqual([['work', 'research']])
    expect(warmProfile).not.toHaveBeenCalled()
  })
})

describe('the row delegates the open and claims no activation authority', () => {
  it('hands a remote Connections row to openRosterBot without activating it', async () => {
    const bot = {
      connectionId: 'work',
      connectionLabel: 'Work',
      name: 'research',
      remoteSource: true,
      sourceScoped: true
    } as RosterRow

    fireEvent.click(renderRow(bot))

    expect(ensureAgent).not.toHaveBeenCalled()
    expect(openRosterBot.mock.calls).toEqual([[bot, { intent: 'in-place' }]])
  })

  it.each([{ metaKey: true }, { ctrlKey: true }])('modifier click %j opens the Bot Chat as a stacked tab', modifiers => {
    const bot = { connectionId: 'local', name: 'research' } as RosterRow

    fireEvent.click(renderRow(bot), modifiers)

    expect(openRosterBot.mock.calls).toEqual([[bot, { intent: 'tab' }]])
  })

  it('never resolves a remote default into the same-named local bot', async () => {
    const bot = {
      connectionId: 'mac-mini',
      connectionLabel: 'Mac Mini',
      name: 'default',
      remoteSource: true,
      sourceScoped: true
    } as RosterRow

    fireEvent.click(renderRow(bot))

    expect(ensureAgent).not.toHaveBeenCalled()
    expect(openRosterBot.mock.calls[0][0].connectionId).toBe('mac-mini')
    expect(notifyError).not.toHaveBeenCalled()
  })
})

describe('the menu opens the same forever-chat a row click does', () => {
  it('opens the canonical chat', async () => {
    const bot = { name: 'alpha' } as RosterRow

    fireEvent.contextMenu(renderRow(bot))
    fireEvent.click(await screen.findByRole('menuitem', { name: translateBotsIn('en')('bot.openBotChat') }))

    expect(openRosterBot.mock.calls).toEqual([[bot]])
  })

  it('"Open Bot Chat in new tab" stacks it beside the current chat', async () => {
    const bot = { name: 'alpha' } as RosterRow

    fireEvent.contextMenu(renderRow(bot))
    fireEvent.click(await screen.findByRole('menuitem', { name: translateBotsIn('en')('bot.openBotChatInNewTab') }))

    expect(openRosterBot.mock.calls).toEqual([[bot, { intent: 'tab' }]])
  })
})

describe('context-menu mutations hydrate the alias first', () => {
  it('reads the backend row before toggling pin, and writes to the alias target', async () => {
    // A non-identity alias (Desktop calls it `worker`, the backend calls it
    // `backend-worker`) must have its CURRENT state hydrated from its own
    // source before the toggle — flipping a locally-assumed value would
    // fight whatever the backend actually holds.
    const bot = {
      connectionId: 'remote-a',
      name: 'worker',
      remoteSource: true,
      route: { connectionId: 'remote-a', mode: 'remote', profile: 'worker', targetProfile: 'backend-worker' },
      sourceScoped: true
    } as RosterRow

    fireEvent.contextMenu(renderRow(bot))
    // The label reads from LOCAL meta (unpinned here); the toggle reads from
    // the hydrated backend row, which says pinned. That divergence is the
    // point — an alias whose state lives elsewhere must not be flipped
    // against a locally-assumed value.
    fireEvent.click(await screen.findByText('Pin to top'))
    await vi.waitFor(() =>
      expect(requestProfile.mock.calls.some(([, method]) => method === 'profiles.configure')).toBe(true)
    )

    expect(ensureBotMetadata).toHaveBeenCalledWith(bot)

    const [route, , params] = requestProfile.mock.calls.find(([, method]) => method === 'profiles.configure')!

    expect(route.profile).toBe('worker')
    expect(params).toMatchObject({ name: 'backend-worker', ui_meta: { 'hermes-bots': { pinned: false } } })
  })
})

describe('Screen auto-open menu switch shares toggleBotScreenAutoOpen with Redesign', () => {
  const aliasBot = {
    connectionId: 'remote-a',
    name: 'worker',
    remoteSource: true,
    route: { connectionId: 'remote-a', mode: 'remote', profile: 'worker', targetProfile: 'backend-worker' },
    sourceScoped: true
  } as RosterRow

  it('delegates to toggleBotScreenAutoOpen, persists screenAutoOpen on and off, and shows the matching toasts', async () => {
    const t = translateBotsIn('en')
    ensureBotMetadata.mockResolvedValueOnce({ screenAutoOpen: false, title: 'Worker Bot' })

    const row = renderRow(aliasBot)
    fireEvent.contextMenu(row)

    const enableItem = await screen.findByRole('menuitemcheckbox', { name: t('screen.autoOpenMenu') })
    expect(enableItem.getAttribute('aria-checked')).toBe('false')

    fireEvent.click(enableItem)

    expect(toggleBotScreenAutoOpen).toHaveBeenCalledExactlyOnceWith(aliasBot)
    await vi.waitFor(() =>
      expect(requestProfile.mock.calls.some(([, method]) => method === 'profiles.configure')).toBe(true)
    )
    expect($botMeta.get()[botMetaKey(aliasBot)]?.screenAutoOpen).toBe(true)
    const [, , enableParams] = requestProfile.mock.calls.find(([, method]) => method === 'profiles.configure')!
    expect(enableParams).toMatchObject({ name: 'backend-worker', ui_meta: { 'hermes-bots': { screenAutoOpen: true } } })
    expect(notify).toHaveBeenCalledExactlyOnceWith({
      kind: 'info',
      message: t('screen.autoOpenOnToast', 'Worker Bot')
    })

    toggleBotScreenAutoOpen.mockClear()
    notify.mockClear()
    requestProfile.mockClear()
    ensureBotMetadata.mockResolvedValueOnce({ screenAutoOpen: true, title: 'Worker Bot' })

    fireEvent.contextMenu(row)

    const disableItem = await screen.findByRole('menuitemcheckbox', { name: t('screen.autoOpenMenu') })
    expect(disableItem.getAttribute('aria-checked')).toBe('true')

    fireEvent.click(disableItem)

    expect(toggleBotScreenAutoOpen).toHaveBeenCalledExactlyOnceWith(aliasBot)
    await vi.waitFor(() =>
      expect(requestProfile.mock.calls.some(([, method]) => method === 'profiles.configure')).toBe(true)
    )
    expect($botMeta.get()[botMetaKey(aliasBot)]?.screenAutoOpen).toBe(false)
    const [, , disableParams] = requestProfile.mock.calls.find(([, method]) => method === 'profiles.configure')!
    expect(disableParams).toMatchObject({
      name: 'backend-worker',
      ui_meta: { 'hermes-bots': { screenAutoOpen: false } }
    })
    expect(notify).toHaveBeenCalledExactlyOnceWith({
      kind: 'info',
      message: t('screen.autoOpenOffToast', 'Worker Bot')
    })
  })

  it('surfaces metadata load errors without persisting when ensureBotMetadata rejects', async () => {
    const t = translateBotsIn('en')
    const failure = new Error('gateway offline')
    ensureBotMetadata.mockRejectedValueOnce(failure)

    fireEvent.contextMenu(renderRow(aliasBot))
    fireEvent.click(await screen.findByRole('menuitemcheckbox', { name: t('screen.autoOpenMenu') }))

    expect(toggleBotScreenAutoOpen).toHaveBeenCalledExactlyOnceWith(aliasBot)
    await vi.waitFor(() => expect(notifyError).toHaveBeenCalledTimes(1))
    expect(notifyError).toHaveBeenCalledExactlyOnceWith(failure, t('bot.metadataLoadFailed'))
    expect(notify).not.toHaveBeenCalled()
    expect($botMeta.get()[botMetaKey(aliasBot)]).toBeUndefined()
    expect(requestProfile.mock.calls.some(([, method]) => method === 'profiles.configure')).toBe(false)
  })
})

describe('age label reflects the last worker run, not only the last conversation (#105874)', () => {
  const nowSec = () => Date.now() / 1000

  it('shows the worker-run age for a delegate-only bot whose worker is past the liveness window', () => {
    // A specialist driven only via delegate_task: its newest human conversation is 11 days old,
    // but it ran a `tool`/`kanban` worker 2h ago (well past the 150s liveness window). The label
    // must read "2h", not "11d" — the busiest bot in the system used to read as the most idle.
    renderRow({
      name: 'auswerter',
      last_session: { last_active: nowSec() - 11 * 86400 },
      worker_session: { last_active: nowSec() - 2 * 3600 }
    } as RosterRow)

    expect(screen.getByText('2h')).toBeTruthy()
    expect(screen.queryByText('11d')).toBeNull()
  })

  it('falls back to conversation age when there is no worker session', () => {
    // worker_session can be absent (None past the 20-row window); the max degrades to the chat age.
    renderRow({
      name: 'chatty',
      last_session: { last_active: nowSec() - 3 * 86400 }
    } as RosterRow)

    expect(screen.getByText('3d')).toBeTruthy()
  })
})

it('offers Disband for a Desktop-run group chat, matching its header action', async () => {
  const onDisband = vi.fn()
  const members = [{ name: 'builder' }]
  render(<GroupRow active={false} group="Local team" members={members} needsYou={false}
    onDisband={onDisband} onNewSection={noop} onOpen={noop} />)
  fireEvent.contextMenu(screen.getByRole('button', { name: /Local team,/ }))
  fireEvent.click(await screen.findByRole('menuitem', { name: 'Disband' }))
  expect(onDisband).toHaveBeenCalledExactlyOnceWith({ name: 'Local team', members })
})

describe('the row shows the bot role beside its name', () => {
  const bot = {
    name: 'scout',
    last_session: { last_active: Date.now() / 1000, preview: 'Sent the Q4 outreach list' }
  } as RosterRow

  async function withMeta(meta: Record<string, unknown>) {
    const { $botMeta, botMetaKey } = await import('./data')

    $botMeta.set({ ...$botMeta.get(), [botMetaKey(bot)]: meta })
  }

  it('renders the role next to the name and keeps the preview line', async () => {
    await withMeta({ role: 'Deep Research', title: 'Scout' })

    const { container } = render(<BotRow bot={bot} onDelete={noop} onEdit={noop} onGroup={noop} onNewSection={noop} />)

    const role = container.querySelector('[data-slot="bot-role"]')
    const name = screen.getByText('Scout')

    expect(role?.textContent).toBe('Deep Research')
    expect(name.parentElement?.contains(role)).toBe(true)
    expect(screen.getByText('Sent the Q4 outreach list')).toBeTruthy()
    expect(screen.getByRole('button').getAttribute('aria-label')).toContain('Scout · Deep Research · @scout')
  })

  it('renders nothing extra without a role, and a description is never promoted to one', async () => {
    await withMeta({ title: 'Scout' })

    const { container } = render(
      <BotRow
        bot={{ ...bot, description: 'Finds sources' }}
        onDelete={noop}
        onEdit={noop}
        onGroup={noop}
        onNewSection={noop}
      />
    )

    expect(container.querySelector('[data-slot="bot-role"]')).toBeNull()
    expect(screen.queryByText('Finds sources')).toBeNull()
  })

  it('shows the role a row’s own backend reports when this desktop has no meta for it', async () => {
    await withMeta({})

    const served = { ...bot, ui_meta: { 'hermes-bots': { role: 'Support' } } } as RosterRow

    const { container } = render(
      <BotRow bot={served} onDelete={noop} onEdit={noop} onGroup={noop} onNewSection={noop} />
    )

    expect(container.querySelector('[data-slot="bot-role"]')?.textContent).toBe('Support')
  })
})
