import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $connection } from '@/store/session'

import { MarkdownTextContent } from './markdown-text'

// #170030: the reserved frame is taller than a wide picture leaves it, and the
// click target used to be the whole frame, so a click on the empty band under
// the picture opened the lightbox.
describe('the empty band under a wide markdown image (#170030)', () => {
  beforeEach(() => {
    $connection.set(null)
  })

  afterEach(() => {
    cleanup()
    vi.restoreAllMocks()
  })

  const frame = (container: HTMLElement) => container.querySelector<HTMLElement>('[data-slot="aui_markdown-image"]')!

  it('takes no clicks, while the picture and its buttons keep theirs', async () => {
    const { container } = render(
      <MarkdownTextContent isRunning={false} text="![a wide picture](https://example.com/wide.jpg)" />
    )

    const image = await screen.findByRole('img', { name: 'a wide picture' })

    expect(frame(container).className).toContain('pointer-events-none')
    expect(image.className).toContain('pointer-events-auto')
    expect(screen.getByRole('button', { name: 'Download image' }).className).toContain('pointer-events-auto')
  })

  // The transcript shows y 0..600 and is scrolled up, so the browser anchors.
  it.each([
    { reshapes: false, top: 300, where: 'on screen' },
    { reshapes: false, top: -100, where: 'partly on screen' },
    { reshapes: true, top: 700, where: 'below the screen' },
    { reshapes: true, top: -500, where: 'above the screen' }
  ])('closes when the picture loads $where: $reshapes', async ({ reshapes, top, where }) => {
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
      return this.dataset.slot === 'aui_thread-viewport' ? new DOMRect(0, 0, 800, 600) : new DOMRect(0, top, 512, 384)
    })
    vi.spyOn(HTMLElement.prototype, 'scrollHeight', 'get').mockReturnValue(5_000)

    const { container } = render(
      <div data-following="false" data-slot="aui_thread-viewport">
        <MarkdownTextContent isRunning={false} text={`![wide](https://example.com/${encodeURIComponent(where)}.jpg)`} />
      </div>
    )

    const image = await screen.findByRole('img', { name: 'wide' })
    Object.defineProperties(image, { naturalHeight: { value: 900 }, naturalWidth: { value: 1600 } })
    fireEvent.load(image)

    expect(parseFloat(frame(container).style.aspectRatio)).toBeCloseTo(reshapes ? 16 / 9 : 4 / 3)
  })
})
