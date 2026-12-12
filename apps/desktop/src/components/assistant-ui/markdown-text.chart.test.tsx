import { cleanup, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { MessageTextContent } from './markdown-text'

afterEach(cleanup)

const FENCE =
  '```chart\n{"type":"bar","title":"Weekly tasks","x":["Mon","Tue"],"series":[{"name":"Tasks","values":[4,7]}]}\n```'

describe('```chart fences', () => {
  it('draw as a chart in the agent’s own messages', async () => {
    render(<MessageTextContent text={`Here is the week:\n\n${FENCE}`} />)

    expect(await screen.findByRole('img', { name: 'Weekly tasks' })).toBeTruthy()
  })

  it('show only their source in foreign text', async () => {
    const { container } = render(<MessageTextContent media={false} previewOnly text={FENCE} />)

    await waitFor(() => expect(container.textContent).toContain('"Weekly tasks"'))
    await new Promise(resolve => setTimeout(resolve, 50))
    expect(screen.queryByRole('img', { name: 'Weekly tasks' })).toBeNull()
  })
})
