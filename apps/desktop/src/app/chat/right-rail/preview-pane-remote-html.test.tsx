import { act, cleanup, render } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import { PreviewPane } from './preview-pane'

afterEach(cleanup)

it('runs self-contained remote pages only inside a restricted, opaque child document', async () => {
  const markup = `<button onclick="this.textContent='Mobile'">Web</button><script>document.title='Ready'</script>`
  const target = {
    dataUrl: `data:text/html;base64,${btoa(markup)}`,
    kind: 'file' as const,
    label: 'tabs.html',
    path: '/srv/tabs.html',
    previewKind: 'html' as const,
    source: '/srv/tabs.html',
    url: 'file:///srv/tabs.html'
  }
  const rendered = render(<PreviewPane target={target} />)
  const frame = rendered.container.querySelector('iframe')!
  expect(frame.getAttribute('sandbox')).toBe('allow-scripts')
  const shell = new DOMParser().parseFromString(frame.srcdoc, 'text/html')
  const child = shell.querySelector('iframe')!
  expect(child.getAttribute('sandbox')).toBe('allow-scripts')
  expect(child.srcdoc).toContain(markup)
  expect(shell.querySelector('base')?.getAttribute('href')).toBe('about:srcdoc')
  expect(shell.querySelector('script,button')).toBeNull()
  expect(shell.querySelector('meta[http-equiv]')?.getAttribute('content')).toContain("frame-src 'none'")
  expect(shell.querySelector('meta[http-equiv]')?.getAttribute('content')).toContain("default-src 'none'")
  await act(async () =>
    rendered.rerender(<PreviewPane target={{ ...target, dataUrl: `data:text/html;base64,${btoa('<p>New</p>')}` }} />)
  )
  expect(rendered.container.querySelector('iframe')?.getAttribute('sandbox')).toBe('')
  expect(rendered.container.querySelector('iframe')?.srcdoc).not.toContain('Mobile')
})
