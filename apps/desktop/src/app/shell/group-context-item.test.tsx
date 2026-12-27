import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeAll, expect, it, vi } from 'vitest'

import { group } from '@/components/pane-shell/tree/model'
import { $layoutTree, noteActiveTreeGroup } from '@/components/pane-shell/tree/store'
import { DropdownMenu, DropdownMenuContent } from '@/components/ui/dropdown-menu'
import { queryClient } from '@/lib/query-client'
import { $confirmRequest, settleConfirm } from '@/store/confirm'
import {
  $overviewContributions,
  type MemberContext,
  type MemberContextUsage,
  publishOverviewContribution
} from '@/store/overview-contributions'
import { $activeSessionId } from '@/store/session'

import { useGroupUsage } from './group-context-item'

const pane = 'plugin-workspace:hermes-bots:group:'
const close = vi.fn()

beforeAll(() => {
  Element.prototype.scrollIntoView = vi.fn()
  Element.prototype.hasPointerCapture = vi.fn(() => false)
  Element.prototype.releasePointerCapture = vi.fn()
})

function Meter({ enabled = true }) {
  const groupUsage = useGroupUsage(enabled)
  const item = groupUsage?.context

  return item ? (
    <>
      <div data-testid="label">{item.label}</div>
      <div data-testid="cache">{groupUsage?.cacheHit}</div>
      <DropdownMenu open>
        <DropdownMenuContent>{typeof item.menuContent === 'function' && item.menuContent(close)}</DropdownMenuContent>
      </DropdownMenu>
    </>
  ) : (
    <>private</>
  )
}

function focus(key: string) {
  const active = key ? pane + key : 'workspace'
  $layoutTree.set(group(['workspace', pane + 'a', pane + 'b'], { active, id: 'main' }))
  noteActiveTreeGroup('main')
}

function publish(key: string, members: MemberContext[], busy = false) {
  publishOverviewContribution({
    key,
    paneId: pane + key,
    render: () => null,
    memberContext: { busy, name: 'Room ' + key, members }
  })
}

function member(id: string, used: number, max = 272000) {
  return {
    id,
    name: id,
    profile: id,
    read: vi.fn(async () => ({ context_used: used, context_max: max, context_estimated: false, version: 'v-' + id })),
    compress: vi.fn(async (_version: string) => true)
  }
}

afterEach(() => {
  cleanup()
  focus('')
  $activeSessionId.set(null)
  $overviewContributions.set({})
  settleConfirm(false)
  queryClient.removeQueries({ queryKey: ['group-context'] })
  vi.clearAllMocks()
})

it('shows both actual windows, ignoring private selection, and only compresses the confirmed member', async () => {
  const first = member('One', 12435)
  const second = member('Two', 15962, 1048576)
  publish('a', [first, second])
  focus('a')
  render(<Meter />)
  const label = screen.getByTestId('label')
  await waitFor(() => expect(label.textContent).toContain('12.4k/272k'))
  expect(label.textContent).toContain('[█░░░░░░░░░] 5%')
  expect(label.textContent).toContain('16k/1M')
  expect(screen.getByText(/15,962.*1,048,576/)).toBeTruthy()
  const text = label.textContent
  act(() => $activeSessionId.set('another-private-session'))
  expect(label.textContent).toBe(text)
  fireEvent.click(screen.getByRole('button', { name: 'Compact Two' }))
  expect(close).toHaveBeenCalled()
  expect($confirmRequest.get()?.title).toContain('Room a · Two')
  expect(second.compress).not.toHaveBeenCalled()
  await act(async () => {
    settleConfirm(true)
  })
  await waitFor(() => expect(second.compress).toHaveBeenCalledWith('v-Two'))
  expect(first.compress).not.toHaveBeenCalled()
  expect(second.read.mock.calls.length).toBeGreaterThan(1)
})

it('discards a pre-compaction poll even if the room was hidden before completion', async () => {
  const bot = member('One', 9000)
  const poll = Promise.withResolvers<Awaited<ReturnType<typeof bot.read>>>()
  const finish = Promise.withResolvers<boolean>()
  bot.compress.mockReturnValueOnce(finish.promise)
  publish('a', [bot])
  focus('a')
  render(<Meter />)
  const button = await screen.findByRole('button', { name: 'Compact One' })
  const key = ['group-context', 'a', undefined, bot.id, bot.profile]
  bot.read.mockReturnValueOnce(poll.promise)
  act(() => { void queryClient.refetchQueries({ queryKey: key }) })
  await waitFor(() => expect(bot.read).toHaveBeenCalledTimes(2))
  fireEvent.click(button)
  await act(async () => { settleConfirm(true) })
  await waitFor(() => expect(bot.compress).toHaveBeenCalledOnce())
  act(() => focus(''))
  await act(async () => finish.resolve(true))
  await act(async () => poll.resolve({ context_used: 8000, context_max: 272000, context_estimated: false, version: 'late' }))
  expect(queryClient.getQueryState(key)?.isInvalidated).toBe(true)
  expect(queryClient.getQueryData(key)).not.toMatchObject({ version: 'late' })
  bot.read.mockResolvedValue({ context_used: 2000, context_max: 272000, context_estimated: true, version: 'after' })
  act(() => focus('a'))
  await waitFor(() => expect(screen.getByTestId('label').textContent).toContain('~2k/272k'))
})

it('opens the native breakdown for one member and routes its confirmation to that member only', async () => {
  const first = member('One', 1000)
  const second = member('Two', 159800)
  const reading = {
    context_used: 159800,
    context_max: 272000,
    context_estimated: true,
    cache_hit_pct: 83,
    version: 'second-tip',
    categories: [
      { id: 'skills', label: 'raw label', tokens: 777, color: 'gold' },
      { id: 'conversation', label: 'chat', tokens: 144700, color: 'teal' }
    ]
  }
  second.read.mockResolvedValue(reading)
  publish('a', [first, second])
  focus('a')
  render(<Meter />)
  const trigger = await screen.findByRole('menuitem', { name: /Two/ })
  expect(screen.getByTestId('cache').textContent).toBe('One — · Two 83%')
  const shortcut = screen.getByRole('button', { name: 'Compact Two' })
  expect(shortcut.parentElement).toBe(screen.getByText(/159,800.*272,000/).parentElement)
  expect(shortcut.parentElement).not.toBe(trigger.parentElement)
  expect(screen.getByTestId('label').textContent).toContain('~159.8k/272k[██████░░░░] ~59%')
  expect(screen.queryByText('Skills')).toBeNull()
  fireEvent.click(trigger)
  expect(await screen.findByText('~159.8k / 272k Tokens')).toBeTruthy()
  expect(screen.getByText('~59% Full')).toBeTruthy()
  expect(screen.getByText('Skills')).toBeTruthy()
  expect(screen.getByText('~777')).toBeTruthy()
  expect(screen.getByText('~144.7k')).toBeTruthy()
  const panel = screen.getByText('Skills').closest('[data-slot="context-usage-panel"]')
  expect(panel?.querySelector('[data-slot="context-usage-bar"]')?.children).toHaveLength(2)
  expect(panel?.querySelector('[data-slot="context-allowance"]')).toBeNull()
  act(() => $activeSessionId.set('irrelevant-private-chat'))
  fireEvent.click(screen.getByRole('button', { name: 'Compact conversation' }))
  expect(close).toHaveBeenCalledOnce()
  expect($confirmRequest.get()?.title).toContain('Room a · Two')
  expect(second.compress).not.toHaveBeenCalled()
  await act(async () => {
    settleConfirm(true)
  })
  await waitFor(() => expect(second.compress).toHaveBeenCalledWith('second-tip'))
  expect(first.compress).not.toHaveBeenCalled()
})

it('drops an open submenu when the same member id belongs to another room and handles older gateways', async () => {
  const bot = member('One', 1000)
  publish('a', [bot])
  publish('b', [member('One', 5000)])
  focus('a')
  render(<Meter />)
  fireEvent.click(await screen.findByRole('menuitem', { name: /One/ }))
  expect(await screen.findByText('No context data yet')).toBeTruthy()
  act(() => focus('b'))
  await waitFor(() => expect(screen.getByTestId('label').textContent).toContain('5k/272k'))
  expect(screen.queryByText('No context data yet')).toBeNull()
  expect(screen.queryByRole('button', { name: 'Compact conversation' })).toBeNull()
  expect(bot.compress).not.toHaveBeenCalled()
})

it.each(['private', 'room', 'busy', 'replaced', 'cancel'])('drops a stale confirmation on %s', async reason => {
  const bot = member('One', 100)
  publish('a', [bot])
  focus('a')
  render(<Meter />)
  fireEvent.click(await screen.findByRole('button', { name: 'Compact One' }))
  await act(async () => {
    if (reason === 'private') {
      focus('')
    }
    if (reason === 'room') {
      focus('b')
    }
    if (reason === 'busy') {
      publish('a', [bot], true)
    }
    if (reason === 'replaced') {
      publish('a', [{ ...bot, profile: 'different' }])
    }
    settleConfirm(reason !== 'cancel')
  })
  expect(bot.compress).not.toHaveBeenCalled()
})

it('marks estimates, refreshes after a turn and drops late data from a different room', async () => {
  const pending = Promise.withResolvers<MemberContextUsage>()
  const old = member('One', 9999)
  old.read.mockReturnValueOnce(pending.promise)
  const next = member('One', 2000)
  next.read.mockResolvedValueOnce({ context_used: 500, context_max: 272000, context_estimated: true, version: 'v0' })
  publish('a', [old])
  publish('b', [next], true)
  focus('a')
  render(<Meter />)
  await waitFor(() => expect(old.read).toHaveBeenCalled())
  act(() => focus('b'))
  const label = screen.getByTestId('label')
  await waitFor(() => expect(label.textContent).toContain('~500/272k'))
  expect(screen.getByRole('button', { name: 'Compact One' }).hasAttribute('disabled')).toBe(true)
  await act(async () => {
    pending.resolve({ context_used: 9999, context_max: 272000, context_estimated: false, version: 'old' })
  })
  expect(label.textContent).toContain('~500/272k')
  act(() => publish('b', [next]))
  await waitFor(() => expect(label.textContent).toContain('2k/272k'))
})

it('replaces a slow initial poll as soon as a turn settles', async () => {
  const before = Promise.withResolvers<MemberContextUsage>()
  const bot = member('One', 5000)
  bot.read.mockReturnValueOnce(before.promise)
  publish('a', [bot], true)
  focus('a')
  render(<Meter />)
  await waitFor(() => expect(bot.read).toHaveBeenCalledTimes(1))
  act(() => publish('a', [bot]))
  const label = screen.getByTestId('label')
  await waitFor(() => expect(label.textContent).toContain('5k/272k'))
  await act(async () => {
    before.resolve({ context_used: 10, context_max: 272000, context_estimated: false, version: 'old' })
  })
  expect(label.textContent).toContain('5k/272k')
})

it('does not read hidden meters or fall back to private data on missing and failed reads', async () => {
  const bot = member('One', 100)
  bot.read.mockRejectedValue(new Error('offline'))
  const dormant = { ...member('Two', 100), read: async () => null }
  publish('a', [bot, dormant, { id: 'p', name: 'Peer', profile: 'remote' }])
  focus('a')
  const view = render(<Meter enabled={false} />)
  expect(bot.read).not.toHaveBeenCalled()
  view.rerender(<Meter />)
  await waitFor(() => expect(bot.read).toHaveBeenCalledTimes(1))
  expect(screen.queryByRole('button')).toBeNull()
  act(() => focus('b'))
  expect(screen.getByTestId('label').textContent).not.toContain('One')
  expect(screen.queryByText('private')).toBeNull()
  act(() => focus(''))
  expect(screen.getByText('private')).toBeTruthy()
})
