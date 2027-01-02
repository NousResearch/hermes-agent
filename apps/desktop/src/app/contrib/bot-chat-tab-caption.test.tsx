/**
 * A Bot Chat's tab names its bot from the first paint and keeps doing so.
 *
 * Its row is hidden, so it is in no sidebar slice until an owner lookup lands,
 * and an open that is not Bot Mode's own (the session switcher, the Inbox)
 * clears the bot scope. Neither may put the draft placeholder over the bot's name.
 */
import { cleanup, render } from '@testing-library/react'
import type { ReactElement, ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { BotChatTabLead, isCanonicalBotChatSession } from '@/components/chat-agent-tab'
import {
  $workspaceOwnerChats,
  $workspaceOwnerLabels,
  setWorkspaceOwnerChats,
  setWorkspaceOwnerLabel
} from '@/components/pane-shell/workspace-scope'
import { I18nProvider } from '@/i18n'
import { $selectedStoredSessionId, $unlistedSessionOwnerRows } from '@/store/session'
import {
  $botChatScopes,
  $sessionTiles,
  type SessionTileWorkspaceScope,
  setSessionTileWorkspaceScope
} from '@/store/session-states'
import { setPortalPreferred } from '@/store/shell-variant'

const { registry } = await import('@/contrib/registry')

await import('./controller')

const BOT_CHAT = 'ada-chat'
const PLAIN_CHAT = 'plain-draft'
const OWNER = 'bot:local::ada'

const BOT_SCOPE: SessionTileWorkspaceScope = {
  workspaceMode: 'bots',
  workspaceOwnerKey: OWNER,
  workspaceTabTitle: 'Bot Chat'
}

interface TabData {
  tabLead?: () => ReactNode
  tabTitle?: () => ReactNode
}

/** What the strip paints: `tabTitle` wins, the registered title is the fallback. */
function caption(paneId: string): string {
  const pane = registry.getArea('panes').find(candidate => candidate.id === paneId)!
  const label = (pane.data as TabData).tabTitle?.() ?? pane.title

  const { container, unmount } = render(
    <I18nProvider configClient={null} initialLocale="en">
      {label}
    </I18nProvider>
  )

  const text = container.textContent ?? ''
  unmount()

  return text
}

const mainLead = () =>
  (
    registry.getArea('panes').find(candidate => candidate.id === 'workspace')!.data as TabData
  ).tabLead?.() as ReactElement

function publishRoster() {
  setWorkspaceOwnerLabel(OWNER, 'Ada')
  setWorkspaceOwnerChats(OWNER, [BOT_CHAT])
}

const surfaces = {
  main: {
    open: (id: string, scope: SessionTileWorkspaceScope) => {
      setSessionTileWorkspaceScope(id, scope)
      $selectedStoredSessionId.set(id)
    },
    pane: () => 'workspace'
  },
  tab: {
    open: (id: string, scope: SessionTileWorkspaceScope) => {
      $sessionTiles.set([{ dir: 'center', storedSessionId: id, ...scope }])
    },
    pane: (id: string) => `session-tile:${id}`
  }
}

describe.each(Object.entries(surfaces))('a Bot Chat in the %s strip slot', (_name, { open, pane }) => {
  const reset = () => {
    $selectedStoredSessionId.set(null)
    $sessionTiles.set([])
    $botChatScopes.set({})
    $unlistedSessionOwnerRows.set([])
    $workspaceOwnerLabels.set({})
    $workspaceOwnerChats.set({})
  }

  beforeEach(() => {
    reset()
    setPortalPreferred(true)
  })

  afterEach(() => {
    cleanup()
    reset()
    setPortalPreferred(false)
  })

  it('names the bot before its hidden row has loaded', () => {
    publishRoster()
    open(BOT_CHAT, BOT_SCOPE)

    expect(caption(pane(BOT_CHAT))).toBe('Ada')
  })

  it('names the bot when an older gateway reports no chat ids for it', () => {
    setWorkspaceOwnerLabel(OWNER, 'Ada')
    open(BOT_CHAT, BOT_SCOPE)

    expect(caption(pane(BOT_CHAT))).toBe('Ada')
  })

  it('keeps the name and the face when the chat is opened again outside Bot Mode', () => {
    publishRoster()
    open(BOT_CHAT, BOT_SCOPE)
    setSessionTileWorkspaceScope(BOT_CHAT, { workspaceMode: 'sessions' })

    expect(caption(pane(BOT_CHAT))).toBe('Ada')
    expect(isCanonicalBotChatSession(BOT_CHAT)).toBe(true)
  })

  it('takes the name as soon as the roster names the chat', () => {
    open(BOT_CHAT, { workspaceMode: 'sessions' })
    expect(caption(pane(BOT_CHAT))).toBe('Untitled chat')

    publishRoster()
    expect(caption(pane(BOT_CHAT))).toBe('Ada')
  })

  it('leaves an ordinary draft and a side thread with the bot on their own names', () => {
    publishRoster()

    for (const scope of [{ workspaceMode: 'sessions' }, { workspaceMode: 'bots', workspaceOwnerKey: OWNER }] as const) {
      open(PLAIN_CHAT, scope)

      expect(caption(pane(PLAIN_CHAT))).toBe('Untitled chat')
      expect(isCanonicalBotChatSession(PLAIN_CHAT)).toBe(false)
    }
  })
})

it('leads the main tab with the bot face when only the roster knows the chat', () => {
  setPortalPreferred(true)
  publishRoster()
  $selectedStoredSessionId.set(BOT_CHAT)

  try {
    expect(mainLead().type).toBe(BotChatTabLead)
  } finally {
    $selectedStoredSessionId.set(null)
    $workspaceOwnerLabels.set({})
    $workspaceOwnerChats.set({})
    setPortalPreferred(false)
  }
})
