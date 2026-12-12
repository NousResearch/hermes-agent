// @vitest-environment jsdom
// Own file: binding the chat tool panels registers each tool's open-state reader, and that outlives
// the test, so the shared tool-panel tests would read Review as closed after it.
import { afterEach, expect, it } from 'vitest'

import { group, split } from '@/components/pane-shell/tree/model'
import { $hiddenTreePanes, $layoutTree, isPaneVisible } from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { closeOverviewPane } from '@/store/overview-pane'
import { $rotatedSessionIds } from '@/store/preview-ownership'
import { $selectedStoredSessionId } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { adoptDraftToolPanel, bindChatToolPanels } from './chat-tool-panel'
import { toggleDeveloperToolPanel } from './developer-tool-panel'

afterEach(() => {
  $layoutTree.set(null)
  $hiddenTreePanes.set(new Set())
  $rotatedSessionIds.set(new Map())
  $selectedStoredSessionId.set(null)
  $shellChoice.set(null)
  closeOverviewPane()
})

// A chat's stored id changes under it on its first send and on a compression rotation; what the
// toggle hid there must still come back on the next Show.
function hideReviewPanel(chat: null | string): () => void {
  $shellChoice.set(true)
  const stopOverview = registry.register({
    id: 'portal-overview',
    area: 'panes',
    data: { placement: 'right', uncloseable: true },
    render: () => null
  })
  $layoutTree.set(
    split('row', [
      group(['sessions']),
      group(['workspace']),
      group(['portal-overview', 'files', 'review'], { active: 'review' })
    ])
  )
  $selectedStoredSessionId.set(chat)
  expect(toggleDeveloperToolPanel()).toBe(true)
  expect(isPaneVisible('review')).toBe(false)

  return stopOverview
}

it('keeps a new chat’s hidden panel through its first send', () => {
  const stopOverview = hideReviewPanel(null)

  adoptDraftToolPanel('chat-new')
  $selectedStoredSessionId.set('chat-new')

  expect(toggleDeveloperToolPanel()).toBe(true)
  expect(isPaneVisible('review')).toBe(true)

  stopOverview()
})

it('keeps a chat’s hidden panel when compression moves it to a new id', () => {
  const stopOverview = hideReviewPanel('chat-a')
  const stopPanels = bindChatToolPanels()

  $rotatedSessionIds.set(new Map([['chat-a', 'chat-a2']]))
  $selectedStoredSessionId.set('chat-a2')

  expect(toggleDeveloperToolPanel()).toBe(true)
  expect(isPaneVisible('review')).toBe(true)

  stopPanels()
  stopOverview()
})
