import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { resolveDomTarget } from '@/app/context-menu/target'

import { MarkdownImage, MarkdownTextContent } from './markdown-text'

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
  it('classifies local document links without probing network shares on render', async () => {
    const normalizePreviewTarget = vi.fn().mockResolvedValue(null)
    desktopWindow.hermesDesktop = { normalizePreviewTarget } as unknown as Window['hermesDesktop']

    render(
      <MarkdownTextContent
        isRunning={false}
        text={'[notes](file://nas/share/notes.txt)\n\n[local](file:///C:/work/local.txt)'}
      />
    )

    await waitFor(() => {
      expect(normalizePreviewTarget).toHaveBeenCalledWith('file:///C:/work/local.txt', undefined, 'automatic')
    })
    expect(normalizePreviewTarget).toHaveBeenCalledTimes(1)
  })

  // Every local source shape an agent writes renders the image through the
  // desktop file bridge with the markdown alt text, instead of "Image blocked".
  it.each([
    ['![Iceland](file:///home/user/Downloads/iceland.png)', '/home/user/Downloads/iceland.png', 'Iceland'],
    ['![](<file:///home/user/My Images/iceland.png>)', '/home/user/My Images/iceland.png', 'iceland.png'],
    ['![chart](D:/work/chart.png)', 'D:/work/chart.png', 'chart'],
    ['![chart](D:\\work\\chart.png)', 'D:\\work\\chart.png', 'chart'],
    ['![chart](file:///D:/work/chart.png)', 'D:\\work\\chart.png', 'chart'],
    ['![chart](~/out/chart.png)', '~/out/chart.png', 'chart']
  ])('%s', async (markdown, nativePath, alt) => {
    const readFileDataUrl = vi.fn().mockResolvedValue('data:image/png;base64,AAAA')
    desktopWindow.hermesDesktop = { readFileDataUrl } as unknown as Window['hermesDesktop']

    render(<MarkdownTextContent isRunning={false} text={markdown} />)

    await waitFor(() => {
      expect(readFileDataUrl).toHaveBeenCalledWith(nativePath, 'automatic')
    })

    const image = await screen.findByRole('img', { name: alt })
    await waitFor(() => {
      expect(image.getAttribute('src')).toBe('data:image/png;base64,AAAA')
    })
  })

  // The image shows from a data: URL, which carries no name, so both ways to save it take the file's.
  it('saves an image under the name of its file, from its button and from the context menu', async () => {
    const saveImageFromUrl = vi.fn().mockResolvedValue(true)

    desktopWindow.hermesDesktop = {
      readFileDataUrl: vi.fn().mockResolvedValue('data:image/png;base64,AAAA'),
      saveImageFromUrl
    } as unknown as Window['hermesDesktop']

    render(<MarkdownTextContent isRunning={false} text="![chart](<file:///home/user/My Images/chart.png>)" />)

    const image = await screen.findByRole('img', { name: 'chart' })
    expect(resolveDomTarget(image).imageSaveName).toBe('chart.png')

    fireEvent.click(screen.getByRole('button', { name: 'Download image' }))

    await waitFor(() =>
      expect(saveImageFromUrl).toHaveBeenCalledExactlyOnceWith({
        suggestedName: 'chart.png',
        url: 'data:image/png;base64,AAAA'
      })
    )
  })

  // Remote SMB / UNC and remote-host file:// markdown images must never
  // auto-read through the desktop file bridge: on Windows, stat/read opens an
  // outbound SMB session and leaks NTLM credentials with zero clicks.
  it.each([
    ['UNC backslash path', '![pixel](\\\\attacker.example\\share\\pixel.png)'],
    ['remote-host file URL', '![pixel](file://attacker.example/share/pixel.png)'],
    ['percent-encoded remote host file URL', '![pixel](file://%61ttacker.example/share/pixel.png)'],
    ['localhost-host file URL', '![pixel](file://localhost/share/pixel.png)'],
    ['four-slash file URL', '![pixel](file:////attacker.example/share/pixel.png)'],
    ['encoded backslash file URL', '![pixel](file:///%5cattacker.example/share/pixel.png)'],
    ['mixed-separator UNC path', '![pixel](/\\attacker.example\\share\\pixel.png)'],
    ['hand-authored #media-image UNC href', '[pixel](#media-image:%5C%5Cattacker.example%5Cshare%5Cpixel.png)'],
    ['hand-authored #media-image remote file URL', '[pixel](#media-image:file%3A%2F%2Fattacker.example%2Fshare%2Fpixel.png)']
  ])('blocks %s from auto-reading through the file bridge', async (_label, markdown) => {
    const readFileDataUrl = vi.fn().mockResolvedValue('data:image/png;base64,AAAA')
    desktopWindow.hermesDesktop = { readFileDataUrl } as unknown as Window['hermesDesktop']

    render(<MarkdownTextContent isRunning={false} text={markdown} />)

    await new Promise(resolve => setTimeout(resolve, 25))
    expect(readFileDataUrl).not.toHaveBeenCalled()
    expect(screen.queryByRole('img')).toBeNull()
  })

  it.each([
    '\\/attacker.example/share/pixel.png',
    '/\\attacker.example\\share\\pixel.png',
    '\\\\attacker.example\\share\\pixel.png',
    '//attacker.example/share/pixel.png',
    'file://attacker.example/share/pixel.png'
  ])('MarkdownImage directly mounts no img for blocked remote target %s', async src => {
    const readFileDataUrl = vi.fn().mockResolvedValue('data:image/png;base64,AAAA')
    desktopWindow.hermesDesktop = { readFileDataUrl } as unknown as Window['hermesDesktop']

    render(<MarkdownImage alt="pixel" src={src} />)

    await new Promise(resolve => setTimeout(resolve, 25))
    expect(readFileDataUrl).not.toHaveBeenCalled()
    expect(screen.queryByRole('img')).toBeNull()
  })

  it('keeps an explicit click-to-open link for UNC media attachments without auto-reading', async () => {
    const readFileDataUrl = vi.fn().mockResolvedValue('data:image/png;base64,AAAA')
    const openExternal = vi.fn().mockResolvedValue({ ok: true })
    desktopWindow.hermesDesktop = { openExternal, readFileDataUrl } as unknown as Window['hermesDesktop']

    render(<MarkdownTextContent isRunning={false} text="[chart](#media:%5C%5Cnas%5Cshare%5Cchart.png)" />)

    await new Promise(resolve => setTimeout(resolve, 25))
    expect(readFileDataUrl).not.toHaveBeenCalled()
    expect(openExternal).not.toHaveBeenCalled()
    expect(screen.queryByRole('img')).toBeNull()

    const link = screen.getByRole('link', { name: 'Open chart.png' })
    fireEvent.click(link)

    expect(openExternal).toHaveBeenCalledWith('\\\\nas\\share\\chart.png')
    expect(readFileDataUrl).not.toHaveBeenCalled()
  })
})
