import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { setSessionOwnerResolver } from '@/api/client'
import type { ClientSessionState } from '@/app/types'
import { $artifactRegistry, $artifactVersionSelection, artifactPreviewTarget, upsertArtifact } from '@/store/artifacts'
import { $currentCwd } from '@/store/session'
import { $sessionStates, knownOwnerForSession } from '@/store/session-states'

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

  it('strips scripts out of svg before it renders inline', async () => {
    const { artifactId } = register(
      'Logo',
      'svg',
      '<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>'
    )

    await renderArtifact(artifactId)

    expect(document.querySelector('svg')).not.toBeNull()
    expect(document.querySelector('svg script')).toBeNull()
  })

  it('offers only the source view for code, which has nothing to render', async () => {
    const { artifactId } = register('Solver', 'code', 'print("hi")')
    await renderArtifact(artifactId)

    expect(screen.queryByRole('button', { name: /rendered/i })).toBeNull()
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

  it('resolves an explainer source in the owning chat’s folder, never the primary’s, and survives a missing owner', async () => {
    const normalizePreviewTarget = vi.fn(async (_target: string, _cwd?: string) => null)
    window.hermesDesktop = { normalizePreviewTarget } as never
    $currentCwd.set('/repo/primary')
    $sessionStates.set({ 'rt-b': { cwd: '/repo/b', storedSessionId: 'chat-b' } as ClientSessionState })
    // chat-b is a local chat with a known owner; chat-gone has none.
    setSessionOwnerResolver(id => (id === 'chat-b' ? { connectionId: LOCAL_CONNECTION_ID, profile: 'default' } : null))
    const spec = JSON.stringify({ steps: [{ label: 'Handle' }], sources: [{ path: 'src/app.ts' }] })
    const result = upsertArtifact('chat-b', { kind: 'explainer', language: 'json', title: 'Trace' }, spec)!
    const target = artifactPreviewTarget($artifactRegistry.get()['chat-b']!.find(r => r.id === result.artifactId)!)

    try {
      await act(async () => {
        render(<ArtifactPreview sessionId="chat-b" target={target} />)
      })
      await waitFor(() => expect(normalizePreviewTarget).toHaveBeenCalledWith('src/app.ts', '/repo/b'))
      cleanup()
      normalizePreviewTarget.mockClear()

      // An owner the renderer knows nothing about: the card still renders, but nothing is
      // resolved anywhere — not against no folder, and never against the primary's.
      await act(async () => {
        render(<ArtifactPreview sessionId="chat-gone" target={target} />)
      })
      expect(screen.getAllByText('app.ts').length).toBeGreaterThan(0)
      expect(normalizePreviewTarget).not.toHaveBeenCalled()
    } finally {
      setSessionOwnerResolver(knownOwnerForSession)
      $sessionStates.set({})
      $currentCwd.set('')
    }
  })

  it('falls back to an empty state when the registry no longer has the artifact', async () => {
    const { artifactId } = register('Dashboard', 'html', '<h1>gone</h1>')
    const record = $artifactRegistry.get()['session-1']!.find(item => item.id === artifactId)!
    const target = artifactPreviewTarget(record)

    $artifactRegistry.set({})

    await act(async () => {
      render(<ArtifactPreview target={target} />)
    })

    expect(screen.queryByTitle('Dashboard')).toBeNull()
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
