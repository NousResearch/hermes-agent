// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { handleServerRequest } from '@/app/session/hooks/use-message-stream/gateway-event/server-requests'
import { group, split } from '@/components/pane-shell/tree/model'
import { $layoutTree, noteActiveTreeGroup, noteHoveredTreeGroup } from '@/components/pane-shell/tree/store'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $previewTabs, closeRightRail, type PreviewTab } from '@/store/preview'
import { handBackPreviewTab, releaseAgentLease, takeControlOfPreviewTab } from '@/store/preview-lease'
import { setSelectedStoredSessionId } from '@/store/session'
import { publishSessionState } from '@/store/session-states'

import type { ServerRequestContext } from '../../session/hooks/use-message-stream/gateway-event/server-request-context'

import { registerPreviewScriptRunner } from './preview-script-runner'
import { openUserPreviewVaultBinding, resetPreviewVaultBindingsForTests } from './preview-vault'

// Saved-login fills into a Browser tab, with and without the user holding it.
// Synthetic pages only: the "script" is a marker string, never a credential.

const deps = {
  activeSessionIdRef: { current: 's-1' },
  sessionInterrupted: () => false,
  sessionStateByRuntimeIdRef: { current: new Map([['rt-1', createClientSessionState('s-1')]]) },
  updateSessionState: (_sessionId, update) => update(createClientSessionState('s-1')),
  upsertToolCall: () => undefined
} as ServerRequestContext['deps']

function browserTab(id: `url:${string}`, url: string): PreviewTab {
  return { id, pinned: false, sessionId: 's-1', target: { kind: 'url', label: 'Browser', source: url, url } }
}

function vault(operation: string, target: string, sessionId = '') {
  const respond = vi.fn()

  handleServerRequest(
    {
      decline: vi.fn(),
      fail: vi.fn(),
      id: `srq-${operation}-${target}`,
      method: 'preview.act',
      params: { action: 'vault', session_id: sessionId, vault: { expression: 'FILL_MARKER', operation, target } },
      profile: 'default',
      respond
    },
    deps,
    's-1'
  )

  return async () => {
    await vi.waitFor(() => expect(respond).toHaveBeenCalledTimes(1), { timeout: 10_000 })

    return JSON.parse(respond.mock.calls[0][0].value) as Record<string, unknown>
  }
}

describe('saved-login fills and Take control', () => {
  let cleanups: Array<() => void> = []
  const ran: string[] = []

  beforeEach(() => {
    for (const cleanup of cleanups) {
      cleanup()
    }

    cleanups = []
    ran.length = 0
    resetPreviewVaultBindingsForTests()
    releaseAgentLease('rt-1')
    handBackPreviewTab('url:login')
    handBackPreviewTab('url:other')
    closeRightRail()
    noteHoveredTreeGroup(null)
    setSelectedStoredSessionId('s-1')
    publishSessionState('rt-1', createClientSessionState('s-1'))
    $previewTabs.set([browserTab('url:login', 'https://login.test'), browserTab('url:other', 'https://other.test')])
    $layoutTree.set(
      split('row', [
        group(['preview-tile:url:login'], { active: 'preview-tile:url:login', id: 'grp-login' }),
        group(['preview-tile:url:other'], { active: 'preview-tile:url:other', id: 'grp-other' })
      ])
    )

    for (const tabId of ['url:login', 'url:other']) {
      cleanups.push(
        registerPreviewScriptRunner(tabId, async expression => {
          ran.push(`${tabId}:${expression}`)

          return JSON.stringify({ filled: true })
        })
      )
    }

    noteActiveTreeGroup('grp-other')
  })

  it('fills the tab the user picked even while they hold it, and every tab is held', async () => {
    takeControlOfPreviewTab('url:login', 'https://login.test')
    takeControlOfPreviewTab('url:other', 'https://other.test')

    const target = openUserPreviewVaultBinding('url:login')!
    const result = await vault('evaluate', target)()

    expect(result).toMatchObject({ success: true })
    expect(ran).toEqual(['url:login:FILL_MARKER'])
  })

  it('never lets the agent fill a tab the user holds', async () => {
    noteActiveTreeGroup('grp-login')

    const opened = await vault('open', '', 'rt-1')()

    expect(opened).toMatchObject({ success: true })
    takeControlOfPreviewTab('url:login', 'https://login.test')

    const result = await vault('evaluate', String(opened.target), 'rt-1')()

    expect(result).toMatchObject({ success: false })
    expect(ran).toEqual([])
  })

  it('taking control while an agent fill waits on the page stops it before it writes', async () => {
    noteActiveTreeGroup('grp-login')
    cleanups.push(
      registerPreviewScriptRunner(
        'url:login',
        (expression, signal) =>
          new Promise((resolve, reject) => {
            signal?.addEventListener('abort', () => reject(new Error('aborted')), { once: true })
            setTimeout(() => {
              ran.push(`url:login:${expression}`)
              resolve('{}')
            }, 2_000)
          })
      )
    )

    const opened = await vault('open', '', 'rt-1')()
    const pending = vault('evaluate', String(opened.target), 'rt-1')

    await new Promise(resolve => setTimeout(resolve, 50))
    takeControlOfPreviewTab('url:login', 'https://login.test')

    expect(await pending()).toMatchObject({ success: false })
    expect(ran).toEqual([])
  })
})
