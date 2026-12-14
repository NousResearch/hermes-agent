import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { $connection } from '@/store/session'

import { MarkdownTextContent } from './markdown-text'

// #170030: the reserved frame is taller than a wide picture leaves it, and the
// click target used to be the whole frame, so a click on the empty band under
// the picture opened the lightbox. The band must stay inert while the picture
// keeps its own click/keyboard affordance and the frame keeps its layout.
describe('markdown image click target (#170030)', () => {
  beforeEach(() => {
    $connection.set(null)
  })

  afterEach(() => {
    cleanup()
  })

  it('leaves the reserved frame inert and gives the picture its pointer events back', async () => {
    const { container } = render(
      <MarkdownTextContent isRunning={false} text={'![a wide picture](https://example.com/wide.jpg)'} />
    )

    const image = await screen.findByRole('img', { name: 'a wide picture' })
    const frame = container.querySelector('[data-slot="aui_markdown-image"]') as HTMLElement
    const button = image.closest('button') as HTMLButtonElement

    expect(frame.className).toContain('pointer-events-none')
    expect(image.className).toContain('pointer-events-auto')

    // Layout and keyboard access are untouched: the frame still sizes the click
    // target (so `max-h-full` resolves) and the button is still the control.
    expect(button.className).toContain('h-full')
    expect(button.tagName).toBe('BUTTON')
    expect(button.disabled).toBe(false)
  })

})
