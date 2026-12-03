import { cleanup, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { MarkdownTextContent } from './markdown-text'

const desktopWindow = window as unknown as { hermesDesktop?: Window['hermesDesktop'] }
const initialHermesDesktop = desktopWindow.hermesDesktop

afterEach(() => {
  vi.restoreAllMocks()
  cleanup()

  if (initialHermesDesktop) {
    desktopWindow.hermesDesktop = initialHermesDesktop
  } else {
    delete desktopWindow.hermesDesktop
  }
})

describe('MarkdownTextContent local images', () => {
  // Every local source shape an agent writes renders the image through the
  // desktop file bridge with the markdown alt text, instead of "Image blocked".
  it.each([
    ['![Iceland](file:///home/user/Downloads/iceland.png)', '/home/user/Downloads/iceland.png', 'Iceland'],
    ['![](<file:///home/user/My Images/iceland.png>)', '/home/user/My Images/iceland.png', 'Image: iceland.png'],
    ['![chart](D:/work/chart.png)', 'D:/work/chart.png', 'chart'],
    ['![chart](D:\\work\\chart.png)', 'D:\\work\\chart.png', 'chart'],
    ['![chart](file:///D:/work/chart.png)', 'D:\\work\\chart.png', 'chart'],
    ['![chart](\\\\server\\share\\chart.png)', '\\\\server\\share\\chart.png', 'chart'],
    ['![chart](~/out/chart.png)', '~/out/chart.png', 'chart']
  ])('%s', async (markdown, nativePath, alt) => {
    const readFileDataUrl = vi.fn().mockResolvedValue('data:image/png;base64,AAAA')
    desktopWindow.hermesDesktop = { readFileDataUrl } as unknown as Window['hermesDesktop']

    render(<MarkdownTextContent isRunning={false} text={markdown} />)

    await waitFor(() => {
      expect(readFileDataUrl).toHaveBeenCalledWith(nativePath)
    })

    const image = await screen.findByRole('img', { name: alt })
    await waitFor(() => {
      expect(image.getAttribute('src')).toBe('data:image/png;base64,AAAA')
    })
  })
})
