import { act, render } from '@testing-library/react'
import { expect, it, vi } from 'vitest'

import { watchPreviewTiles } from '@/app/chat/preview-tile'
import { group } from '@/components/pane-shell/tree/model'
import { LayoutTreeRoot } from '@/components/pane-shell/tree/renderer'
import { declareDefaultTree, watchContributedPanes } from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { $previewTabs, dropPreviewTabsForProfile, openPreview, setPreviewScope } from '@/store/preview'
import { $selectedStoredSessionId } from '@/store/session'
import { stubMenuDomApis } from '@/test/jsdom'

vi.mock('./real-profile-consent-dialog', () => ({ RealProfileConsentDialog: () => null }))

it('keeps a bot’s Browser connected while another bot is active and releases it when the owner is deleted', () => {
  stubMenuDomApis()
  vi.stubGlobal('hermesDesktop', { openExternal: vi.fn() })
  registry.register({ area: 'panes', data: { placement: 'main' }, id: 'workspace', render: () => null })
  declareDefaultTree(group(['workspace'], { active: 'workspace', id: 'main' }))
  watchContributedPanes()
  watchPreviewTiles()

  const url = 'https://example.test/start'
  const openBrowser = () => openPreview({ kind: 'url', label: 'Example', source: url, url })
  const switchTo = (profile: string) => {
    act(() => {
      $selectedStoredSessionId.set(`chat-${profile}`)
      setPreviewScope(profile)
    })
  }

  switchTo('alpha')
  openBrowser()
  const tabId = $previewTabs.get()[0]!.id
  const { container } = render(<LayoutTreeRoot />)
  const host = () => container.querySelector(`[data-pane-host="preview-tile:${tabId}"]`)
  const guest = host()?.querySelector('webview')

  expect(guest).toBeDefined()
  expect(host()?.hasAttribute('inert')).toBe(false)

  switchTo('beta')
  expect($previewTabs.get()).toEqual([])
  expect(host()?.hasAttribute('inert')).toBe(true)
  expect(host()?.querySelector('webview')).toBe(guest)

  act(openBrowser)
  const beta = container.querySelector('webview:not([partition="persist:hermes-preview-alpha"])')
  expect(beta?.getAttribute('partition')).toBe('persist:hermes-preview-beta')

  switchTo('alpha')
  expect(host()?.hasAttribute('inert')).toBe(false)
  expect(host()?.querySelector('webview')).toBe(guest)

  switchTo('beta')
  act(() => dropPreviewTabsForProfile('alpha'))
  expect(guest?.isConnected).toBe(false)
  expect(host()).toBeNull()
  expect(beta?.isConnected).toBe(true)
})
