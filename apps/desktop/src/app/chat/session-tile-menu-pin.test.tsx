// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { $pinnedSessionIds } from '@/store/layout'
import { $sessions } from '@/store/session'
import type { SessionInfo } from '@/types/hermes'

import { SessionTabMenu } from './session-tile'

const STORED = 'tab-menu-pin'

const row = (overrides: Partial<SessionInfo> = {}): SessionInfo =>
  ({
    cwd: null,
    ended_at: null,
    id: STORED,
    input_tokens: 0,
    is_active: true,
    last_active: 1,
    message_count: 1,
    model: null,
    output_tokens: 0,
    parent_session_id: null,
    preview: null,
    source: 'desktop',
    started_at: 1,
    title: 'Tab',
    tool_call_count: 0,
    ...overrides
  }) as SessionInfo

function renderMenu() {
  return render(
    <SessionTabMenu storedSessionId={STORED} tabPaneId={`session-tile:${STORED}`}>
      <button type="button">Tab</button>
    </SessionTabMenu>
  )
}

async function openMenu() {
  fireEvent.contextMenu(screen.getByRole('button', { name: 'Tab' }))

  return screen.findByRole('menu')
}

describe('tab menu pin verb', () => {
  beforeEach(() => {
    $sessions.set([])
    $pinnedSessionIds.set([])
  })

  afterEach(() => {
    cleanup()
    $sessions.set([])
    $pinnedSessionIds.set([])
  })

  it("follows the row's backend pin flag, which the local set never adopted", async () => {
    $sessions.set([row({ pinned: true })])
    renderMenu()

    await openMenu()
    expect(await screen.findByRole('menuitem', { name: 'Unpin' })).toBeTruthy()
    fireEvent.keyDown(screen.getByRole('menu'), { key: 'Escape' })

    // A list refresh reports the pin gone: the open menu's verb must follow it.
    act(() => $sessions.set([row({ pinned: false })]))

    await openMenu()
    expect(await screen.findByRole('menuitem', { name: 'Pin' })).toBeTruthy()
  })

  it('offers Unpin for a pin the local set holds and follows it being dropped', async () => {
    $sessions.set([row({ pinned: false })])
    $pinnedSessionIds.set([STORED])
    renderMenu()

    await openMenu()
    expect(await screen.findByRole('menuitem', { name: 'Unpin' })).toBeTruthy()
    fireEvent.keyDown(screen.getByRole('menu'), { key: 'Escape' })

    act(() => $pinnedSessionIds.set([]))

    await openMenu()
    expect(await screen.findByRole('menuitem', { name: 'Pin' })).toBeTruthy()
  })
})
