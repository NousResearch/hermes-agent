// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'

import { $desktopMetricsGate, resetDesktopMetricsForTests } from './desktop-metrics'
import { recordIaAction } from './ia-metrics'
import { $shellChoice } from './shell-variant'

vi.mock('./ia-metrics', () => ({ recordIaAction: vi.fn() }))

import {
  noteChatPluginCardDeclined,
  noteChatPluginCardInstallClicked,
  noteChatPluginCardOffered,
  resetChatPluginCardMetricsForTests
} from './chat-plugin-card-metrics'

const recorded = vi.mocked(recordIaAction)

beforeEach(() => {
  window.localStorage.clear()
  $apiRequestScope.set({ connectionId: 'gateway', profile: 'default' })
  resetDesktopMetricsForTests()
  resetChatPluginCardMetricsForTests()
  $shellChoice.set(true)
  // The consent answer: collection is on for the bound scope.
  $desktopMetricsGate.set('on')
  recorded.mockClear()
})

describe('the in-chat plugin card counters', () => {
  it('sends nothing while consent is off, and does not spend the session before an opt-in', () => {
    $desktopMetricsGate.set('off')
    noteChatPluginCardOffered('session-a')
    noteChatPluginCardInstallClicked('session-a')
    noteChatPluginCardDeclined('session-a')
    expect(recorded).not.toHaveBeenCalled()

    $desktopMetricsGate.set('on')
    noteChatPluginCardOffered('session-a')
    expect(recorded).toHaveBeenCalledTimes(1)
    expect(recorded).toHaveBeenCalledWith('ia.chat_plugin_card.offered', 'state')
  })

  it('sends nothing outside the redesigned IA scope, and keeps the session until it is on', () => {
    $shellChoice.set(false)
    noteChatPluginCardOffered('session-a')
    noteChatPluginCardInstallClicked('session-a')
    noteChatPluginCardDeclined('session-a')
    expect(recorded).not.toHaveBeenCalled()

    $shellChoice.set(true)
    noteChatPluginCardInstallClicked('session-a')
    expect(recorded).toHaveBeenCalledTimes(1)
    expect(recorded).toHaveBeenCalledWith('ia.chat_plugin_card.install_clicked', 'click')
  })

  it('counts offered, install_clicked and declined at most once per session', () => {
    noteChatPluginCardOffered('session-a')
    noteChatPluginCardOffered('session-a')
    noteChatPluginCardInstallClicked('session-a')
    noteChatPluginCardInstallClicked('session-a')
    noteChatPluginCardDeclined('session-a')
    noteChatPluginCardDeclined('session-a')

    expect(recorded.mock.calls).toEqual([
      ['ia.chat_plugin_card.offered', 'state'],
      ['ia.chat_plugin_card.install_clicked', 'click'],
      ['ia.chat_plugin_card.declined', 'click']
    ])
  })

  it('counts each distinct session once', () => {
    for (const session of ['session-a', 'session-b', 'session-a']) {
      noteChatPluginCardOffered(session)
      noteChatPluginCardInstallClicked(session)
      noteChatPluginCardDeclined(session)
    }

    expect(recorded.mock.calls).toEqual([
      ['ia.chat_plugin_card.offered', 'state'],
      ['ia.chat_plugin_card.install_clicked', 'click'],
      ['ia.chat_plugin_card.declined', 'click'],
      ['ia.chat_plugin_card.offered', 'state'],
      ['ia.chat_plugin_card.install_clicked', 'click'],
      ['ia.chat_plugin_card.declined', 'click']
    ])
  })

  it('clears its latches on a consent change, so a new period may count the session again', () => {
    noteChatPluginCardOffered('session-a')
    expect(recorded).toHaveBeenCalledTimes(1)

    $desktopMetricsGate.set('off')
    $desktopMetricsGate.set('on')

    noteChatPluginCardOffered('session-a')
    expect(recorded).toHaveBeenCalledTimes(2)
  })

  it('passes only closed action codes: never the session id or a plugin name', () => {
    const session = 'session-secret-42'
    noteChatPluginCardOffered(session)
    noteChatPluginCardInstallClicked(session)
    noteChatPluginCardDeclined(session)

    expect(recorded.mock.calls).toEqual([
      ['ia.chat_plugin_card.offered', 'state'],
      ['ia.chat_plugin_card.install_clicked', 'click'],
      ['ia.chat_plugin_card.declined', 'click']
    ])
    expect(JSON.stringify(recorded.mock.calls)).not.toContain('secret')
    expect(JSON.stringify(recorded.mock.calls)).not.toContain('nvidia')
  })
})
