/**
 * The Sessions sidebar pane registers at module import, before `I18nProvider`
 * has fetched `display.language`, so its string `title` is whatever English
 * `translateNow` sampled then. The strip label must come from `tabTitle`,
 * which subscribes to the live locale.
 */
import type { ReactElement, ReactNode } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'

import { SessionStatusDot } from '@/app/chat/session-status-dot'
import { BotChatTabLead } from '@/components/chat-agent-tab'
import { $workspaceOwnerLabels, setWorkspaceOwnerLabel } from '@/components/pane-shell/workspace-scope'
import { I18nProvider, setRuntimeI18nLocale } from '@/i18n'
import { $selectedStoredSessionId } from '@/store/session'
import { $botChatScopes, $sessionTiles } from '@/store/session-states'
import { setPortalPreferred } from '@/store/shell-variant'

const { registry } = await import('@/contrib/registry')

await import('./controller')

describe('the Sessions pane tab label', () => {
  it('follows the live locale instead of the register-time title', () => {
    const sessions = registry.getArea('panes').find(c => c.id === 'sessions')!
    const tabTitle = (sessions.data as { tabTitle: () => ReactNode }).tabTitle

    const inLocale = (locale: string) =>
      renderToStaticMarkup(
        <I18nProvider configClient={null} initialLocale={locale}>
          {tabTitle()}
        </I18nProvider>
      )

    expect(inLocale('ru')).not.toBe(inLocale('en'))
  })

  it('is joined by every other string-titled chrome pane, with a string twin for the zone menu / drag ghost', () => {
    const chrome = (id: string) =>
      registry.getArea('panes').find(c => c.id === id)!.data as {
        tabTitle: () => ReactNode
        tabTitleText: () => string
      }

    const inLocale = (id: string, locale: string) =>
      renderToStaticMarkup(
        <I18nProvider configClient={null} initialLocale={locale}>
          {chrome(id).tabTitle()}
        </I18nProvider>
      )

    for (const id of ['terminal', 'files']) {
      expect(inLocale(id, 'ru')).not.toBe(inLocale(id, 'en'))
    }

    const ruSessions = inLocale('sessions', 'ru')
    const ruFiles = inLocale('files', 'ru')

    // The non-React readers (zone menu Show/Hide rows, drag ghost chip) call
    // the string twin at menu-open / drag-start, so it follows the runtime
    // locale set after registration — not the English `title` sampled at import.
    setRuntimeI18nLocale('ru')

    try {
      expect(chrome('sessions').tabTitleText()).toBe(ruSessions)
      expect(chrome('files').tabTitleText()).toBe(ruFiles)
    } finally {
      setRuntimeI18nLocale('en')
    }
  })
})

describe('the workspace tab lead', () => {
  it('follows the runtime shell and the bot scope', () => {
    const leadType = () => {
      const data = registry.getArea('panes').find(candidate => candidate.id === 'workspace')!.data as {
        tabLead?: () => ReactNode
      }

      return (data.tabLead?.() as ReactElement | undefined)?.type
    }

    setPortalPreferred(false)
    $sessionTiles.set([])
    $botChatScopes.set({
      'bot-chat': { workspaceMode: 'bots', workspaceOwnerKey: 'bot:ada', workspaceTabTitle: 'Bot Chat' }
    })
    $selectedStoredSessionId.set('bot-chat')

    try {
      expect(leadType()).toBe(SessionStatusDot)

      setPortalPreferred(true)
      expect(leadType()).toBe(BotChatTabLead)

      $botChatScopes.set({})
      expect(leadType()).toBeUndefined()
    } finally {
      $botChatScopes.set({})
      $selectedStoredSessionId.set(null)
      $sessionTiles.set([])
      setPortalPreferred(false)
    }
  })

  it('captions a hidden canonical bot chat by its bot name instead of falling back to the draft title (#150067)', () => {
    const workspacePane = () => registry.getArea('panes').find(candidate => candidate.id === 'workspace')!

    const prevLabels = $workspaceOwnerLabels.get()
    setWorkspaceOwnerLabel('bot:ada', 'Ada')
    $sessionTiles.set([])
    $botChatScopes.set({
      'bot-chat': { workspaceMode: 'bots', workspaceOwnerKey: 'bot:ada', workspaceTabTitle: 'Bot Chat' }
    })
    $selectedStoredSessionId.set('bot-chat')

    try {
      const pane = workspacePane()
      const data = pane.data as { tabTitle?: () => ReactNode }

      expect(pane.title).toBe('Ada')
      // `tabTitle` wins over `title` in the strip renderer; a hidden bot chat
      // has no sidebar row, so leaving `tabTitle` set would still render
      // "New session" over the resolved bot caption.
      expect(data.tabTitle).toBeUndefined()

      // A plain session without a sidebar row still gets the live draft title.
      $botChatScopes.set({})
      const draftData = workspacePane().data as { tabTitle?: () => ReactNode }
      expect(draftData.tabTitle).toBeTypeOf('function')
    } finally {
      $botChatScopes.set({})
      $selectedStoredSessionId.set(null)
      $sessionTiles.set([])
      $workspaceOwnerLabels.set(prevLabels)
    }
  })
})
