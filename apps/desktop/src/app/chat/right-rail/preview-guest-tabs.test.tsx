import { act, cleanup, render } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { $previewTabs, closeRightRail, openPreview } from '@/store/preview'

import { PreviewPane } from './preview-pane'

vi.mock('./real-profile-consent-dialog', () => ({
  RealProfileConsentDialog: () => null
}))

const desktopWindow = window as unknown as { hermesDesktop?: Window['hermesDesktop'] }
const initialHermesDesktop = desktopWindow.hermesDesktop

afterEach(() => {
  cleanup()
  closeRightRail()

  if (initialHermesDesktop) {
    desktopWindow.hermesDesktop = initialHermesDesktop
  } else {
    delete desktopWindow.hermesDesktop
  }
})

// electron/preview-guest-popups.ts admits the click and the address; the pane hosting that guest opens it.
it('opens a page’s new tab beside the page that asked, and ignores another guest', async () => {
  const openExternal = vi.fn(async () => undefined)
  let ask!: (request: { guestId: number; url: string }) => void
  desktopWindow.hermesDesktop = {
    onPreviewGuestOpenTab: (callback: typeof ask) => {
      ask = callback

      return () => undefined
    },
    openExternal
  } as unknown as Window['hermesDesktop']

  openPreview({ kind: 'url', label: 'Shop', source: 'http://localhost:8501', url: 'http://localhost:8501' })
  const [opener] = $previewTabs.get()
  let rendered!: ReturnType<typeof render>

  await act(async () => {
    rendered = render(<PreviewPane tabId={opener.id} target={opener.target} />)
  })

  const webview = rendered.container.querySelector('webview') as HTMLElement & { getWebContentsId: () => number }
  webview.getWebContentsId = () => 7
  expect(webview.hasAttribute('allowpopups')).toBe(true)

  act(() => ask({ guestId: 8, url: 'https://example.com/other' }))
  act(() => ask({ guestId: 7, url: 'https://example.com/item' }))

  expect($previewTabs.get().map(tab => tab.target.url)).toEqual(['http://localhost:8501', 'https://example.com/item'])
  expect(openExternal).not.toHaveBeenCalled()
})
