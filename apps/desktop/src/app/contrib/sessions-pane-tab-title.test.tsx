/**
 * The Sessions sidebar pane registers at module import, before `I18nProvider`
 * has fetched `display.language`, so its string `title` is whatever English
 * `translateNow` sampled then. The strip label must come from `tabTitle`,
 * which subscribes to the live locale.
 */
import type { ReactElement, ReactNode } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'

import { SessionStatusDot } from '@/app/chat/session-status-dot'
import { PortalChatTabMark } from '@/app/chat/sidebar/portal/portal-live-mark'
import { BotChatTabLead } from '@/components/chat-agent-tab'
import { I18nProvider, setRuntimeI18nLocale } from '@/i18n'
import { $selectedStoredSessionId } from '@/store/session'
import { $botChatScopes, $sessionTiles } from '@/store/session-states'
import { setPortalPreferred } from '@/store/shell-variant'
import { registerLegacyLocale } from '@/test/legacy-locales'

const { registry } = await import('@/contrib/registry')

await import('./controller')

describe('the Sessions pane tab label', () => {
  // Russian arrives as an installed pack, the way it reaches a user.
  let disposeRu = () => {}

  beforeAll(() => {
    disposeRu = registerLegacyLocale('ru')
  })

  afterAll(() => disposeRu())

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
      expect(leadType()).toBe(PortalChatTabMark)
    } finally {
      $botChatScopes.set({})
      $selectedStoredSessionId.set(null)
      $sessionTiles.set([])
      setPortalPreferred(false)
    }
  })
})
