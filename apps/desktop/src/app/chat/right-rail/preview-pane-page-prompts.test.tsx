// @vitest-environment jsdom
import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { PaneVisibleContext } from '@/components/pane-shell/pane-visibility'

import type { PreviewPermissionEvent } from '../../../../electron/preview-guest-permissions'
import type { PreviewSignInEvent } from '../../../../electron/preview-guest-sign-in'

import { PreviewPane } from './preview-pane'

vi.mock('./real-profile-consent-dialog', () => ({ RealProfileConsentDialog: () => null }))

const target = {
  kind: 'url',
  label: 'Preview',
  source: 'http://localhost:8502',
  url: 'http://localhost:8502'
} as const

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

it('shows in its bar what the page was given, and the address of a site asking for a sign-in', async () => {
  let permission!: (event: PreviewPermissionEvent) => void
  let signIn!: (event: PreviewSignInEvent) => void
  const stopPreviewCapture = vi.fn(async () => undefined)
  vi.stubGlobal(
    'IntersectionObserver',
    class {
      disconnect = () => undefined
      observe = () => undefined
    }
  )
  vi.stubGlobal('hermesDesktop', {
    onPreviewPermission: (callback: typeof permission) => {
      permission = callback

      return () => undefined
    },
    onPreviewSignIn: (callback: typeof signIn) => {
      signIn = callback

      return () => undefined
    },
    stopPreviewCapture
  })

  let rendered!: ReturnType<typeof render>

  await act(async () => {
    rendered = render(
      <PaneVisibleContext value={true}>
        <PreviewPane tabId="url:prompts" target={target} />
      </PaneVisibleContext>
    )
  })
  Object.assign(rendered.container.querySelector('webview')!, { getWebContentsId: () => 63 })

  await act(async () =>
    permission({ inUse: ['camera'], request: null, site: 'http://localhost:8502', webContentsId: 63 })
  )
  fireEvent.click(rendered.getByRole('button', { name: /^This page can use your camera\./ }))
  expect(stopPreviewCapture).toHaveBeenCalledExactlyOnceWith(63)

  const address = 'https://asking.test/private'
  await act(async () =>
    signIn({
      request: { address, coversPage: true, id: 1, origin: 'https://asking.test', retry: false },
      webContentsId: 63
    })
  )
  expect(rendered.getByDisplayValue(address)).toBeTruthy()
})
