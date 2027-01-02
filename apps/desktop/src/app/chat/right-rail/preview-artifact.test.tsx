import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $artifactRegistry, $artifactVersionSelection, artifactPreviewTarget, upsertArtifact } from '@/store/artifacts'

import { ArtifactPreview } from './preview-artifact'

function register(title: string, kind: 'code' | 'html' | 'svg', content: string) {
  const result = upsertArtifact('session-1', { kind, language: kind === 'code' ? 'python' : kind, title }, content)

  if (!result) {
    throw new Error('artifact did not register')
  }

  return result
}

async function renderArtifact(artifactId: string) {
  const record = $artifactRegistry.get()['session-1']!.find(item => item.id === artifactId)!

  await act(async () => {
    render(<ArtifactPreview target={artifactPreviewTarget(record)} />)
  })
}

describe('ArtifactPreview', () => {
  afterEach(() => {
    cleanup()
    $artifactRegistry.set({})
    $artifactVersionSelection.set({})
    Reflect.deleteProperty(window, 'hermesDesktop')
  })

  it('renders html in a scripts-only sandboxed frame the parent app is unreachable from', async () => {
    const { artifactId } = register('Dashboard', 'html', '<h1>Hi</h1>')
    await renderArtifact(artifactId)

    const frame = screen.getByTitle('Dashboard') as HTMLIFrameElement

    expect(frame.getAttribute('sandbox')).toBe('allow-scripts')
    expect(frame.srcdoc).toContain('<h1>Hi</h1>')
    // No allow-same-origin: scripts inside cannot reach the renderer's origin.
    expect(frame.getAttribute('sandbox')).not.toContain('same-origin')
  })

  it('opens a browser-hosted HTML blob without corrupting it as a file URL', async () => {
    const openPreviewInBrowser = vi.fn().mockResolvedValue(undefined)
    window.hermesDesktop = {
      openExternal: vi.fn().mockResolvedValue(undefined),
      openPreviewInBrowser,
      saveImageBuffer: vi.fn().mockResolvedValue('blob:http://localhost/artifact')
    } as never
    const { artifactId } = register('Dashboard', 'html', '<h1>Hi</h1>')
    await renderArtifact(artifactId)

    fireEvent.click(screen.getByRole('button', { name: /open in browser/i }))

    await waitFor(() => {
      expect(openPreviewInBrowser).toHaveBeenCalledWith('blob:http://localhost/artifact')
    })
  })

  it('renders svg as an image, so its script, <style> and ids never enter the app document', async () => {
    const { artifactId } = register(
      'Logo',
      'svg',
      '<svg xmlns="http://www.w3.org/2000/svg"><style>body{background:red}</style><script>alert(1)</script></svg>'
    )

    await renderArtifact(artifactId)

    expect((screen.getByAltText('Logo') as HTMLImageElement).src).toMatch(/^data:image\/svg\+xml/)
    expect(window.document.querySelector('svg script, svg style')).toBeNull()
  })

  it('offers only the source view for code, which has nothing to render', async () => {
    const { artifactId } = register('Solver', 'code', 'print("hi")')
    await renderArtifact(artifactId)

    expect(screen.queryByRole('button', { name: 'PREVIEW' })).toBeNull()
  })

  it('shows the version stepper once an artifact has history, and follows the selection', async () => {
    register('Dashboard', 'html', '<h1>v1</h1>')
    const { artifactId } = register('Dashboard', 'html', '<h1>v2</h1>')
    await renderArtifact(artifactId)

    expect(screen.getByText('v2 of 2')).toBeTruthy()
    expect((screen.getByTitle('Dashboard') as HTMLIFrameElement).srcdoc).toContain('v2')

    await act(async () => {
      $artifactVersionSelection.set({ [artifactId]: 0 })
    })

    expect(screen.getByText('v1 of 2')).toBeTruthy()
    expect((screen.getByTitle('Dashboard') as HTMLIFrameElement).srcdoc).toContain('v1')
  })

  it('copies the selected version immediately despite a pending write for another version', async () => {
    const pending = Promise.withResolvers<boolean>()
    const writeClipboard = vi.fn().mockReturnValueOnce(pending.promise).mockResolvedValueOnce(true)
    window.hermesDesktop = { writeClipboard } as never
    register('Dashboard', 'html', '<h1>v1</h1>')
    const { artifactId } = register('Dashboard', 'html', '<h1>v2</h1>')
    await renderArtifact(artifactId)
    const button = screen.getByRole('button', { name: 'Copy content' })
    fireEvent.click(button)
    expect(button.dataset.copyFeedback).toBe('copying')
    await act(async () => {
      $artifactVersionSelection.set({ [artifactId]: 0 })
    })
    const previous = screen.getByRole('button', { name: 'Copy content' })
    expect(previous.dataset.copyFeedback).toBeUndefined()
    await act(async () => previous.click())
    expect(writeClipboard.mock.calls).toEqual([['<h1>v2</h1>'], ['<h1>v1</h1>']])
    await act(async () => pending.reject(new Error('superseded')))
    expect(previous.dataset.copyFeedback).toBe('copied')
  })

  it('hides the stepper for a single-version artifact', async () => {
    const { artifactId } = register('Dashboard', 'html', '<h1>only</h1>')
    await renderArtifact(artifactId)

    expect(screen.queryByText('v1 of 1')).toBeNull()
  })

  it('picks up a new version in an already-open tab', async () => {
    const { artifactId } = register('Dashboard', 'html', '<h1>v1</h1>')
    await renderArtifact(artifactId)

    await act(async () => {
      register('Dashboard', 'html', '<h1>v2</h1>')
    })

    expect((screen.getByTitle('Dashboard') as HTMLIFrameElement).srcdoc).toContain('v2')
  })

  it('gives the missing-artifact state a Close that closes its tab', async () => {
    const { artifactId } = register('Dashboard', 'html', '<h1>gone</h1>')
    const record = $artifactRegistry.get()['session-1']!.find(item => item.id === artifactId)!
    const target = artifactPreviewTarget(record)
    const onClose = vi.fn()

    $artifactRegistry.set({})

    await act(async () => {
      render(<ArtifactPreview onClose={onClose} target={target} />)
    })

    expect(screen.getByText('Artifact unavailable')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Close' }))
    expect(onClose).toHaveBeenCalledOnce()
  })
})
