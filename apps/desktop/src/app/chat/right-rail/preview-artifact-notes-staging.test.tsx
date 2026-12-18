import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $artifactRegistry, $artifactVersionSelection, artifactPreviewTarget, upsertArtifact } from '@/store/artifacts'
import { $sessions } from '@/store/session'

import {
  markActiveComposer,
  onComposerDraftRequests,
  onComposerInsertRequest,
  onComposerSubmitRequest
} from '../composer/focus'

import { ArtifactPreview } from './preview-artifact'
import {
  $artifactNoteDrafts,
  $artifactNotes,
  ARTIFACT_NOTE_MESSAGE,
  openArtifactNoteDraft
} from './preview-artifact-notes'

/**
 * Synthetic renderer: each "composer" is a draft-bus subscriber the way a
 * mounted ChatView composer is (answers for the sessions it currently owns).
 * Two of them model a split window; `ids` is mutable to model a chat or
 * profile switch inside the same surface.
 */
function mountComposer(initialIds: string[], initialText = '', visible = true) {
  const state = { ids: initialIds, text: initialText, writable: true }

  const off = onComposerDraftRequests(
    { getIds: () => state.ids, isActive: () => false, isVisible: () => visible },
    {
      read: () => state.text,
      write: text => {
        if (!state.writable) {
          return false
        }

        state.text = text

        return true
      }
    }
  )

  return { off, state }
}

function pickerMeta(frame: HTMLIFrameElement): { hash: string; nonce: string } {
  const match = /var meta=(\{.*?\});/.exec(frame.getAttribute('srcdoc') ?? '')

  if (!match) {
    throw new Error('picker not installed')
  }

  return JSON.parse(match[1]!.replace(/\\u003c/g, '<'))
}

async function stageOneNote(sessionId: string, title: string, note: string) {
  const { artifactId } = upsertArtifact(sessionId, { kind: 'html', language: 'html', title }, '<h1>Hi</h1>')!
  const record = $artifactRegistry.get()[sessionId]!.find(item => item.id === artifactId)!

  await act(async () => {
    render(<ArtifactPreview target={artifactPreviewTarget(record)} />)
  })

  fireEvent.click(screen.getByRole('button', { name: 'Notes' }))
  const frame = screen.getByTitle(title) as HTMLIFrameElement
  const meta = pickerMeta(frame)

  act(() => {
    window.dispatchEvent(
      new MessageEvent('message', {
        data: {
          hash: meta.hash,
          kind: 'element',
          label: 'h1',
          nonce: meta.nonce,
          quote: '',
          rect: { height: 1, width: 1, x: 0, y: 0 },
          type: ARTIFACT_NOTE_MESSAGE
        },
        source: frame.contentWindow
      })
    )
  })

  fireEvent.change(screen.getByRole('textbox', { name: 'Describe the edit…' }), { target: { value: note } })
  fireEvent.click(screen.getByRole('button', { name: 'Add note' }))

  return artifactId
}

/** A visible chat surface on screen — the shape the old optimistic stage
 *  trusted as "a composer will take it", whichever chat it belonged to. */
function showVisibleSurface(target: string) {
  const surface = window.document.createElement('div')
  surface.dataset.composerTarget = target
  surface.dataset.composerSurfaceId = `surface-${target}`
  window.document.body.appendChild(surface)

  return () => surface.remove()
}

const send = async () => {
  await act(async () => {
    fireEvent.click(screen.getByRole('button', { name: 'Add 1 to composer' }))
  })
}

describe('artifact notes staging', () => {
  const offs: (() => void)[] = []

  afterEach(() => {
    offs.splice(0).forEach(off => off())
    cleanup()
    $artifactRegistry.set({})
    $artifactVersionSelection.set({})
    $artifactNotes.set({})
    $artifactNoteDrafts.set({})
    markActiveComposer('main')
  })

  it('lands only in the source chat composer in a split window, appending to its draft and never submitting', async () => {
    const source = mountComposer(['session-src'], 'my draft')
    const other = mountComposer(['session-other'], 'other draft')
    const inserted = vi.fn()
    const submitted = vi.fn()
    offs.push(
      source.off,
      other.off,
      showVisibleSurface('main'),
      onComposerInsertRequest(inserted),
      onComposerSubmitRequest(submitted)
    )
    // The focused composer is the other chat; the old 'active' routing landed there.
    markActiveComposer('main')

    const artifactId = await stageOneNote('session-src', 'Page', 'Bigger headline')
    await send()

    await waitFor(() => expect($artifactNotes.get()[artifactId] ?? []).toHaveLength(0))
    expect(source.state.text.startsWith('my draft\n\n')).toBe(true)
    expect(source.state.text).toContain('Bigger headline')
    expect(other.state.text).toBe('other draft')
    expect(inserted).not.toHaveBeenCalled()
    await new Promise(resolve => setTimeout(resolve, 20))
    expect(submitted).not.toHaveBeenCalled()
  })

  it('addresses the stable draft key of a compressed chat', async () => {
    const original = $sessions.get()
    offs.push(() => $sessions.set(original))
    $sessions.set([{ id: 'tip', _lineage_root_id: 'root' } as never])
    const source = mountComposer(['runtime', 'root'])
    offs.push(source.off)
    await stageOneNote('tip', 'Page', 'Keep the edit')
    await send()
    expect(source.state.text).toContain('Keep the edit')
  })

  it('skips the hidden duplicate even when it registered first', async () => {
    const hidden = mountComposer(['same'], 'parked', false)
    const visible = mountComposer(['same'], 'visible')
    offs.push(hidden.off, visible.off)
    await stageOneNote('same', 'Page', 'Visible edit')
    await send()
    expect(hidden.state.text).toBe('parked')
    expect(visible.state.text).toContain('Visible edit')
  })

  it('keeps the notes when the source chat or profile is no longer mounted (switched away)', async () => {
    const surface = mountComposer(['session-src'])
    offs.push(surface.off, showVisibleSurface('main'))

    const artifactId = await stageOneNote('session-src', 'Card', 'Bold')
    // Same surface, now showing another chat (chat or profile switch).
    surface.state.ids = ['session-other-profile']
    await send()

    await waitFor(() =>
      expect((screen.getByRole('button', { name: 'Add 1 to composer' }) as HTMLButtonElement).disabled).toBe(false)
    )
    expect($artifactNotes.get()[artifactId]).toHaveLength(1)
    expect(surface.state.text).toBe('')
  })

  it('keeps the notes when the write is refused or the reply is dropped', async () => {
    const refusing = mountComposer(['session-src'], 'kept')
    refusing.state.writable = false
    offs.push(refusing.off, showVisibleSurface('main'))

    const artifactId = await stageOneNote('session-src', 'Hero', 'Tighter')
    await send()
    await waitFor(() =>
      expect((screen.getByRole('button', { name: 'Add 1 to composer' }) as HTMLButtonElement).disabled).toBe(false)
    )
    expect($artifactNotes.get()[artifactId]).toHaveLength(1)
    expect(refusing.state.text).toBe('kept')

    // Composer unmounts entirely: the request times out with no claimant.
    refusing.off()
    await send()
    await waitFor(() =>
      expect((screen.getByRole('button', { name: 'Add 1 to composer' }) as HTMLButtonElement).disabled).toBe(false)
    )
    expect($artifactNotes.get()[artifactId]).toHaveLength(1)
  })

  it('never carries the previous draft or its notes into a reused session id during a read', async () => {
    const { wipeSessionListsForGatewaySwitch } = await import('@/store/gateway-switch')
    const writes: string[] = []
    const stop = onComposerDraftRequests(
      { getIds: () => ['session-src'], isActive: () => false },
      {
        read: () => {
          wipeSessionListsForGatewaySwitch()

          return 'private original draft'
        },
        write: text => writes.push(text) > 0
      }
    )
    offs.push(stop, showVisibleSurface('main'))
    await stageOneNote('session-src', 'Switch', 'Old note')
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Add 1 to composer' }))
    })
    expect(writes).toEqual([])
  })

  it('separates area drafts at the same viewport position on different parts of a page', () => {
    const pick = { kind: 'area' as const, label: '', quote: '', rect: { height: 20, width: 80, x: 10, y: 30 } }
    const at = (y: number) => openArtifactNoteDraft('a', 'hash', 1, { ...pick, scroll: { x: 0, y } })
    expect(at(0).key).not.toBe(at(640).key)
  })

  it('a gateway switch wipes notes and drafts, and a stage acknowledged after it edits nothing', async () => {
    const { wipeSessionListsForGatewaySwitch } = await import('@/store/gateway-switch')
    const source = mountComposer(['session-src'])
    offs.push(source.off, showVisibleSurface('main'))
    const artifactId = await stageOneNote('session-src', 'Late', 'Old backend note')
    const hash = $artifactRegistry.get()['session-src']![0]!.versions[0]!.hash
    openArtifactNoteDraft(artifactId, hash, 1, {
      kind: 'element',
      label: 'p',
      quote: '',
      rect: { height: 1, width: 1, x: 0, y: 0 }
    })
    expect(Object.keys($artifactNoteDrafts.get())).toEqual([artifactId])

    // The switch commits while the composer write is in flight.
    source.off()
    const late = mountComposerWith(['session-src'], () => wipeSessionListsForGatewaySwitch())
    offs.push(late.off)
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Add 1 to composer' }))
    })

    await waitFor(() => expect(late.state.text).toContain('Old backend note'))
    expect($artifactNotes.get()).toEqual({})
    expect($artifactNoteDrafts.get()).toEqual({})
  })
})

function mountComposerWith(ids: string[], onWrite: () => void) {
  const state = { text: '' }
  const off = onComposerDraftRequests(
    { getIds: () => ids, isActive: () => false },
    {
      read: () => state.text,
      write: text => {
        state.text = text
        onWrite()

        return true
      }
    }
  )

  return { off, state }
}
