import { cleanup, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { MarkdownTextContent } from './markdown-text'

vi.stubGlobal('IntersectionObserver', undefined)

// An ```explainer fence is credential-masked only once it parses into a spec.
// Until then (mid-stream prefix, chunk load, malformed final fence, preview-only
// text) the transcript must show a placeholder, never the fence body.
const SECRET = 'hunter2-example-pass'

const VALID = JSON.stringify({
  title: 'POST /login trace',
  renderer: 'trace',
  samples: [{ label: 'request body', value: `{"user":"ada","password":"${SECRET}"}` }],
  steps: [{ from: 'Browser', to: 'API', label: 'POST /login' }]
})

const fenced = (body: string, close = true) => `Here:\n\n\`\`\`explainer\n${body}\n${close ? '```\n' : ''}`

const leaked = (container: HTMLElement) => container.textContent?.includes(SECRET) ?? false

afterEach(cleanup)

describe('explainer fence fallback', () => {
  it('shows a placeholder, not the raw prefix, while the fence streams', async () => {
    const prefix = VALID.slice(0, VALID.indexOf(SECRET) + SECRET.length)
    const { container } = render(<MarkdownTextContent isRunning text={fenced(prefix, false)} />)

    await waitFor(() => expect(container.querySelector('[data-slot="aui_explainer-placeholder"]')).toBeTruthy())
    expect(leaked(container)).toBe(false)
  })

  it('shows a placeholder for a malformed settled fence', async () => {
    const { container } = render(<MarkdownTextContent isRunning={false} text={fenced(`{"password":"${SECRET}", oops`)} />)

    await waitFor(() => expect(container.querySelector('[data-slot="aui_explainer-placeholder"]')).toBeTruthy())
    expect(leaked(container)).toBe(false)
  })

  it('shows a placeholder in preview-only text', () => {
    const { container } = render(<MarkdownTextContent isRunning={false} previewOnly text={fenced(VALID)} />)

    expect(container.querySelector('[data-slot="aui_explainer-placeholder"]')).toBeTruthy()
    expect(leaked(container)).toBe(false)
  })

  it('renders the masked explainer once the spec is valid', async () => {
    const { container } = render(<MarkdownTextContent isRunning={false} text={fenced(VALID)} />)

    await screen.findByText('POST /login trace')
    expect(container.querySelector('[data-slot="aui_explainer-placeholder"]')).toBeNull()
    expect(leaked(container)).toBe(false)
  })
})
