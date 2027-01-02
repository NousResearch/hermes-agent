import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry } from '@/global'
import { __resetSessionLinkTitleCache } from '@/lib/session-link-title'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $previewTabs, closeRightRail } from '@/store/preview'
import { $sessions } from '@/store/session'

import { DirectiveContent } from './directive-content'
import { MarkdownTextContent, MessageTextContent } from './markdown-text'
import { TranscriptOwnerContext } from './transcript-owner-context'

const openSession = vi.fn()

vi.mock('@/app/open-session', () => ({
  openSession: (...args: unknown[]) => openSession(...args)
}))

const desktopWindow = window as unknown as { hermesDesktop?: Window['hermesDesktop'] }

afterEach(() => {
  cleanup()
  closeRightRail()
  openSession.mockClear()
  delete desktopWindow.hermesDesktop
  __resetSessionLinkTitleCache()
})

// Both surfaces render a session ref differently — an inline link in agent
// prose, a chip in the user's own message — but either one opens the session
// it names via the shared door (focus if on screen, else a stacked tab).
describe('session refs open the session', () => {
  it('opens the session from an agent-written link', async () => {
    render(<MarkdownTextContent isRunning={false} text="Picked up in @session:work/20260101_abc123 last night." />)

    fireEvent.click(await screen.findByTitle('work/20260101_abc123'))

    await vi.waitFor(() => expect(openSession).toHaveBeenCalledWith('20260101_abc123', expect.any(Function), 'tab'))
  })

  it('opens the session from a chip in the user transcript', async () => {
    render(<DirectiveContent text="pick up @session:work/20260101_abc123 please" />)

    const chip = screen.getByTitle('work/20260101_abc123')

    expect(chip.tagName).toBe('BUTTON')
    fireEvent.click(chip)

    await vi.waitFor(() => expect(openSession).toHaveBeenCalledWith('20260101_abc123', expect.any(Function), 'tab'))
  })
})

describe('with two gateways connected', () => {
  const text = 'Picked up in @session:20260101_abc123 last night.'
  const writtenBy = { connectionId: 'gw-a', profile: 'default' }

  const click = async (holding: string[]) => {
    $connectionsRegistry.set({ connections: [{ id: 'gw-a' }, { id: 'gw-b' }] } as DesktopConnectionsRegistry)
    desktopWindow.hermesDesktop = {
      api: async ({ connectionId, path }: { connectionId: string; path: string }) => {
        if (path === '/api/profiles') {
          return { profiles: [{ name: 'default' }] }
        }

        if (!holding.includes(connectionId)) {
          throw new Error('404: {"detail":"Session not found"}')
        }

        return { id: '20260101_abc123' }
      }
    } as unknown as Window['hermesDesktop']

    return async () => fireEvent.click(await screen.findByTitle('20260101_abc123'))
  }

  afterEach(() => {
    $connectionsRegistry.set(null)
    $sessions.set([])
    clearNotifications()
  })

  it('opens a link on the gateway of the agent that wrote it', async () => {
    const open = await click(['gw-a', 'gw-b'])

    render(<MessageTextContent media={false} owner={writtenBy} text={text} />)
    await open()

    await vi.waitFor(() =>
      expect(openSession).toHaveBeenCalledWith('20260101_abc123', expect.any(Function), 'tab', {
        ownerRoute: writtenBy,
        workspaceMode: 'sessions'
      })
    )
  })

  it('gives the gateway that received a link no preference when a person sent it', async () => {
    const open = await click(['gw-a', 'gw-b'])

    render(
      <TranscriptOwnerContext.Provider value={writtenBy}>
        <DirectiveContent text={text} />
      </TranscriptOwnerContext.Provider>
    )
    await open()

    await vi.waitFor(() => expect($notifications.get()).toHaveLength(1))
    expect(openSession).not.toHaveBeenCalled()
  })

  it('says so when it cannot tell which gateway a link means', async () => {
    const open = await click(['gw-a', 'gw-b'])

    render(<MessageTextContent media={false} text={text} />)
    await open()

    await vi.waitFor(() => expect($notifications.get()).toHaveLength(1))
    expect(openSession).not.toHaveBeenCalled()
  })
})

// A url the user sent renders as a chip too, and it opens in the IN-APP
// browser — the same door the composer's hover pill uses, so a link behaves
// the same before and after send.
describe('url refs open in the browser pane', () => {
  it('opens a url chip in the user transcript', async () => {
    const openExternal = vi.fn().mockResolvedValue(undefined)

    desktopWindow.hermesDesktop = { openExternal } as unknown as Window['hermesDesktop']

    render(<DirectiveContent text="see @url:`https://example.com/docs` when you can" />)

    const chip = screen.getByTitle('https://example.com/docs')

    // A real anchor now — that is what gives the chip the link gestures
    // (⌘-click escape, right-click link menu) that a button never had.
    expect(chip.tagName).toBe('A')
    fireEvent.click(chip)

    expect(openExternal).not.toHaveBeenCalled()
    await vi.waitFor(() => expect($previewTabs.get().at(-1)?.target.url).toBe('https://example.com/docs'))
  })
})
