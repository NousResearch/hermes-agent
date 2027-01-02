import { cleanup, fireEvent, render } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { $shellChoice } from '@/store/shell-variant'

import { PreviewPane } from './preview-pane'

afterEach(() => {
  cleanup()
  globalThis.document.documentElement.removeAttribute('data-hermes-desktop-host')
  $shellChoice.set(false)
  vi.unstubAllGlobals()
})

it('opens the address typed into a new Browser tab, not the blank page the tab started on', async () => {
  globalThis.document.documentElement.dataset.hermesDesktopHost = 'browser'
  $shellChoice.set(true)
  const openPreviewInBrowser = vi.fn(async () => undefined)
  vi.stubGlobal('hermesDesktop', { openPreviewInBrowser })

  const target = { kind: 'url' as const, label: 'Browser', source: 'about:blank', url: 'about:blank' }
  const rendered = render(<PreviewPane embedded target={target} />)
  const address = rendered.getByRole('textbox', { name: 'Address' })
  fireEvent.change(address, { target: { value: 'https://example.com/typed' } })
  fireEvent.keyDown(address, { key: 'Enter' })

  fireEvent.click(await rendered.findByRole('button', { name: 'Open in browser' }))
  expect(openPreviewInBrowser).toHaveBeenCalledExactlyOnceWith('https://example.com/typed')
})
