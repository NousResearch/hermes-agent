import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $browserPages } from '@/store/browser-pages'
import { $rightRailActiveTabId } from '@/store/layout'
import { $previewTabs } from '@/store/preview'

import { PreviewPane } from './preview-pane'

// The consent dialog has its own test file and needs a QueryClientProvider;
// this test exercises the pane's navigation/webview wiring, not the prompt,
// so isolate it the way the pane's other collaborators are.
vi.mock('./real-profile-consent-dialog', () => ({
  RealProfileConsentDialog: () => null
}))

describe('PreviewPane navigation', () => {
  beforeEach(() => {
    vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) =>
      window.setTimeout(() => callback(Date.now()), 0)
    )
    vi.stubGlobal('cancelAnimationFrame', (id: number) => window.clearTimeout(id))
  })

  afterEach(() => {
    cleanup()
    $previewTabs.set([])
    $browserPages.set({})
    $rightRailActiveTabId.set(null)
    vi.unstubAllGlobals()
  })

  it('ignores subframe did-navigate-in-page while projecting main-frame in-page navigation', async () => {
    const topUrl = 'https://example.com/app'
    const iframeUrl = 'https://iframe.example/widget#step-2'
    const nextTopUrl = 'https://example.com/app#settings'
    const tabId = 'url:https://example.com/app'
    const target = { kind: 'url' as const, label: 'Preview', source: topUrl, url: topUrl }

    $previewTabs.set([{ id: tabId, target }])
    $rightRailActiveTabId.set(tabId)

    let rendered!: ReturnType<typeof render>
    await act(async () => {
      rendered = render(<PreviewPane tabId={tabId} target={target} />)
    })

    const webview = rendered.container.querySelector('webview') as HTMLElement
    let guestUrl = topUrl
    Object.assign(webview, { getURL: () => guestUrl })

    act(() => {
      webview.dispatchEvent(Object.assign(new Event('did-navigate'), { url: topUrl }))
    })

    const address = rendered.getByRole('textbox', { name: 'Address' }) as HTMLInputElement
    expect(address.value).toBe(topUrl)
    expect($browserPages.get()[tabId]?.url).toBe(topUrl)

    act(() => {
      webview.dispatchEvent(Object.assign(new Event('did-navigate-in-page'), { isMainFrame: false, url: iframeUrl }))
    })

    expect(address.value).toBe(topUrl)
    expect($browserPages.get()[tabId]?.url).toBe(topUrl)

    guestUrl = nextTopUrl
    act(() => {
      webview.dispatchEvent(Object.assign(new Event('did-navigate-in-page'), { isMainFrame: true, url: nextTopUrl }))
    })

    expect(address.value).toBe(nextTopUrl)
    expect($browserPages.get()[tabId]?.url).toBe(nextTopUrl)
  })
})
