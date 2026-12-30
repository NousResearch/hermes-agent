import { cleanup, render, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $rightRailActiveTabId } from '@/store/layout'
import { closeRightRail, openPreview } from '@/store/preview'

import { PreviewPane } from './preview-pane'
import { readActivePreview } from './preview-reader'
import { invalidatePreviewScriptRunner } from './preview-script-runner'

vi.mock('./real-profile-consent-dialog', () => ({ RealProfileConsentDialog: () => null }))

const originalDesktop = window.hermesDesktop

afterEach(() => {
  cleanup()
  closeRightRail()
  vi.useRealTimers()
  window.hermesDesktop = originalDesktop
})

describe('reading a page whose view is slow or late', () => {
  it.each(['never answers', 'answers from the next page'])(
    'keeps the text and its address when the view %s',
    async how => {
      const target = { kind: 'url' as const, label: 'A', source: 'https://a.example', url: 'https://a.example' }
      openPreview(target)
      const tabId = $rightRailActiveTabId.get()!
      const { container } = render(<PreviewPane tabId={tabId} target={target} />)
      let url = 'https://a.example/text'

      Object.assign(container.querySelector('webview')!, {
        executeJavaScript: async () => undefined,
        getTitle: () => 'T',
        getURL: () => url,
        getWebContentsId: () => 42
      })

      window.hermesDesktop = {
        ...originalDesktop,
        beginPreviewGuestActivity: async () => 1,
        endPreviewGuestActivity: async () => {},
        executePreviewGuestScript: async (_token: number, code: string) => {
          if (!code.includes('getSelection')) {
            return { page: 'a', parts: ['A content'] }
          }

          if (how === 'never answers') {
            return new Promise(() => {})
          }

          url = 'https://b.example/next'
          invalidatePreviewScriptRunner(tabId, url)

          return { selected: null, shown: { before: 0, pieces: ['A content'], size: 9 } }
        }
      } as unknown as Window['hermesDesktop']

      const read = vi.fn()
      void readActivePreview().then(read)
      // The bridge to a popped-out browser gives the whole read 8 seconds.
      await waitFor(() => expect(read).toHaveBeenCalled(), { timeout: 3_000 })

      expect(read.mock.calls[0][0]).toMatchObject({ text: 'A content', url: 'https://a.example/text' })
      expect(read.mock.calls[0][0]).not.toHaveProperty('visible_start')
    }
  )
})
