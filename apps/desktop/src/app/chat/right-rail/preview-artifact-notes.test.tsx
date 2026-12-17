import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $artifactRegistry, $artifactVersionSelection, artifactPreviewTarget, upsertArtifact } from '@/store/artifacts'

import { onComposerInsertRequest, onComposerSubmitRequest } from '../composer/focus'

import { ArtifactPreview } from './preview-artifact'
import { $artifactNotes, ARTIFACT_NOTE_MESSAGE } from './preview-artifact-notes'

function pickerMeta(frame: HTMLIFrameElement): { hash: string; nonce: string } {
  const match = /var meta=(\{.*?\});/.exec(frame.getAttribute('srcdoc') ?? '')

  if (!match) {
    throw new Error('picker not installed')
  }

  return JSON.parse(match[1]!.replace(/\\u003c/g, '<'))
}

function post(source: MessageEventSource | null, data: Record<string, unknown>) {
  act(() => {
    window.dispatchEvent(new MessageEvent('message', { data, source }))
  })
}

const pick = (meta: { hash: string; nonce: string }, label: string) => ({
  hash: meta.hash,
  kind: 'element',
  label,
  nonce: meta.nonce,
  quote: '',
  rect: { height: 20, width: 100, x: 4, y: 8 },
  type: ARTIFACT_NOTE_MESSAGE
})

describe('artifact edit notes', () => {
  afterEach(() => {
    cleanup()
    $artifactRegistry.set({})
    $artifactVersionSelection.set({})
    $artifactNotes.set({})
    window.document.body.innerHTML = ''
  })

  it('keeps notes bound to the version they were made on, refuses stale or forged picks, and never submits', async () => {
    upsertArtifact('session-1', { kind: 'html', language: 'html', title: 'Landing' }, '<h1>One</h1>')
    const { artifactId } = upsertArtifact(
      'session-1',
      { kind: 'html', language: 'html', title: 'Landing' },
      '<h1>Two</h1><p>Body</p><button>Go</button>'
    )!

    const record = $artifactRegistry.get()['session-1']!.find(item => item.id === artifactId)!
    const composer = window.document.createElement('div')
    composer.dataset.composerTarget = 'main'
    composer.dataset.composerSurfaceId = 'surface-1'
    window.document.body.appendChild(composer)

    const inserted: string[] = []
    const submitted = vi.fn()
    const stopInsert = onComposerInsertRequest(detail => inserted.push(detail.text))
    const stopSubmit = onComposerSubmitRequest(submitted)

    await act(async () => {
      render(<ArtifactPreview target={artifactPreviewTarget(record)} />)
    })

    const frame = () => screen.getByTitle('Landing') as HTMLIFrameElement
    expect(frame().getAttribute('srcdoc')).not.toContain(ARTIFACT_NOTE_MESSAGE)

    fireEvent.click(screen.getByRole('button', { name: 'Notes' }))
    expect(frame().getAttribute('sandbox')).toBe('allow-scripts')
    const v2 = pickerMeta(frame())
    expect(v2.hash).toBe(record.versions[1]!.hash)

    // Forged: right nonce + hash, but not from the mounted frame window.
    post(window, pick(v2, 'h1'))
    expect(screen.queryByTestId('artifact-note-draft')).toBeNull()

    // Foreign: from the frame, wrong nonce.
    post(frame().contentWindow, { ...pick(v2, 'h1'), nonce: 'guess' })
    expect(screen.queryByTestId('artifact-note-draft')).toBeNull()

    for (const [label, note] of [
      ['h1', 'Bigger headline'],
      ['p', 'Shorter copy'],
      ['button', 'Make it blue']
    ] as const) {
      post(frame().contentWindow, pick(v2, label))
      fireEvent.change(screen.getByRole('textbox', { name: 'Describe the edit…' }), { target: { value: note } })
      fireEvent.click(screen.getByRole('button', { name: 'Add note' }))
    }

    expect($artifactNotes.get()[artifactId]).toHaveLength(3)

    // Switch to version 1: a new nonce/hash is minted; a late v2 pick is stale.
    fireEvent.click(screen.getByRole('button', { name: 'Older version' }))
    const v1 = pickerMeta(frame())
    expect(v1.hash).toBe(record.versions[0]!.hash)
    expect(v1.nonce).not.toBe(v2.nonce)
    post(frame().contentWindow, pick(v2, 'h1'))
    post(frame().contentWindow, { ...pick(v1, 'h1'), hash: v2.hash })
    expect(screen.queryByTestId('artifact-note-draft')).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: 'Add 3 to composer' }))

    await waitFor(() => expect(inserted).toHaveLength(1))
    const text = inserted[0]!
    expect(text).toContain('made on v2')
    expect(text.match(/\[v2 · /g)).toHaveLength(3)
    expect(text).not.toContain('[v1')
    expect(text).toContain('element `button`: Make it blue')
    expect(submitted).not.toHaveBeenCalled()
    expect($artifactNotes.get()[artifactId]).toBeUndefined()

    stopInsert()
    stopSubmit()
  })

  it('fails closed with no visible composer and keeps the notes', async () => {
    const { artifactId } = upsertArtifact('session-2', { kind: 'html', language: 'html', title: 'Card' }, '<p>x</p>')!
    const record = $artifactRegistry.get()['session-2']!.find(item => item.id === artifactId)!

    await act(async () => {
      render(<ArtifactPreview target={artifactPreviewTarget(record)} />)
    })

    fireEvent.click(screen.getByRole('button', { name: 'Notes' }))
    const frame = screen.getByTitle('Card') as HTMLIFrameElement
    post(frame.contentWindow, pick(pickerMeta(frame), 'p'))
    fireEvent.change(screen.getByRole('textbox', { name: 'Describe the edit…' }), { target: { value: 'Bold' } })
    fireEvent.click(screen.getByRole('button', { name: 'Add note' }))
    fireEvent.click(screen.getByRole('button', { name: 'Add 1 to composer' }))

    expect($artifactNotes.get()[artifactId]).toHaveLength(1)
  })
})
