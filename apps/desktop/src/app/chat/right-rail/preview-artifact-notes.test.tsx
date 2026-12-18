import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $artifactRegistry, $artifactVersionSelection, artifactPreviewTarget, upsertArtifact } from '@/store/artifacts'

import { onComposerDraftRequests, onComposerSubmitRequest } from '../composer/focus'

import { ArtifactPreview } from './preview-artifact'
import {
  $artifactNoteDrafts,
  $artifactNotes,
  addArtifactNote,
  ARTIFACT_NOTE_MAX_CHARS,
  ARTIFACT_NOTE_MESSAGE
} from './preview-artifact-notes'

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
    $artifactNoteDrafts.set({})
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

    // The source chat's composer, answering draft reads/writes on the bus.
    const inserted: string[] = []
    const submitted = vi.fn()
    const stopInsert = onComposerDraftRequests(
      { getIds: () => ['session-1'], isActive: () => false },
      {
        read: () => '',
        write: text => {
          inserted.push(text)

          return true
        }
      }
    )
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
    expect($artifactNotes.get()[artifactId] ?? []).toHaveLength(0)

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

  it('keeps unsaved drafts per target and version across re-picks, toggles, version and pane switches', async () => {
    upsertArtifact('session-3', { kind: 'html', language: 'html', title: 'Deck' }, '<h1>One</h1>')
    const { artifactId } = upsertArtifact(
      'session-3',
      { kind: 'html', language: 'html', title: 'Deck' },
      '<h1>Two</h1>'
    )!
    const record = $artifactRegistry.get()['session-3']!.find(item => item.id === artifactId)!
    const box = () => screen.getByRole('textbox', { name: 'Describe the edit…' }) as HTMLTextAreaElement
    const frame = () => screen.getByTitle('Deck') as HTMLIFrameElement
    const type = (value: string) => fireEvent.change(box(), { target: { value } })

    const view = await act(async () => render(<ArtifactPreview target={artifactPreviewTarget(record)} />))
    fireEvent.click(screen.getByRole('button', { name: 'Notes' }))

    post(frame().contentWindow, pick(pickerMeta(frame()), 'h1'))
    type('Bigger headline')
    // Another target opens an empty editor; the first draft stays resumable.
    post(frame().contentWindow, pick(pickerMeta(frame()), 'p'))
    expect(box().value).toBe('')
    expect(screen.getByTestId('artifact-note-parked').textContent).toContain('Bigger headline')
    post(frame().contentWindow, pick(pickerMeta(frame()), 'h1'))
    expect(box().value).toBe('Bigger headline')

    // Notes mode off/on.
    fireEvent.click(screen.getByRole('button', { name: 'Notes' }))
    expect(screen.queryByTestId('artifact-note-draft')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Notes' }))
    expect(box().value).toBe('Bigger headline')

    // Version switch: v1 has its own (empty) editor state; v2's draft returns with v2.
    fireEvent.click(screen.getByRole('button', { name: 'Older version' }))
    expect(screen.queryByTestId('artifact-note-draft')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Newer version' }))
    expect(box().value).toBe('Bigger headline')

    // Pane reused / remounted (another artifact, chat switch): the draft is not component state.
    view.unmount()
    await act(async () => {
      render(<ArtifactPreview target={artifactPreviewTarget(record)} />)
    })
    fireEvent.click(screen.getByRole('button', { name: 'Notes' }))
    expect(box().value).toBe('Bigger headline')
    expect($artifactNotes.get()[artifactId]).toBeUndefined()
  })

  it('distinguishes reused version numbers and keeps an unsaved edit at the note limit', async () => {
    const { artifactId } = upsertArtifact('limit', { kind: 'html', language: 'html', title: 'Cap' }, '<p>x</p>')!
    const record = $artifactRegistry.get()['limit']![0]!
    for (let i = 0; i < 50; i++) {
      addArtifactNote({
        artifactId, kind: 'element', label: 'p', note: 'edit', quote: '',
        rect: { height: 10, width: 10, x: 0, y: 0 }, versionHash: i ? 'bbbb2222' : 'aaaa1111', versionNumber: 20
      })
    }
    await act(async () => { render(<ArtifactPreview target={artifactPreviewTarget(record)} />) })
    fireEvent.click(screen.getByRole('button', { name: 'Notes' }))
    const frame = screen.getByTitle('Cap') as HTMLIFrameElement
    post(frame.contentWindow, pick(pickerMeta(frame), 'p'))
    const box = screen.getByRole('textbox') as HTMLTextAreaElement
    fireEvent.change(box, { target: { value: 'another edit' } })
    expect((screen.getByRole('button', { name: 'Add note' }) as HTMLButtonElement).disabled).toBe(true)
    expect(screen.getByRole('status').textContent).toContain('50/50')
    const list = screen.getByTestId('artifact-note-list').textContent
    expect(list).toContain('v20 · aaaa1111')
    expect(list).toContain('v20 · bbbb2222')
    fireEvent.click(screen.getAllByRole('button', { name: 'Remove note' })[0]!)
    expect(box.value).toBe('another edit')
    expect((screen.getByRole('button', { name: 'Add note' }) as HTMLButtonElement).disabled).toBe(false)
  })

  it('shows the 2000-character limit while typing and refuses, never clips, an over-limit note', async () => {
    const { artifactId } = upsertArtifact('session-4', { kind: 'html', language: 'html', title: 'Long' }, '<p>x</p>')!
    const record = $artifactRegistry.get()['session-4']!.find(item => item.id === artifactId)!

    await act(async () => {
      render(<ArtifactPreview target={artifactPreviewTarget(record)} />)
    })
    fireEvent.click(screen.getByRole('button', { name: 'Notes' }))
    const frame = screen.getByTitle('Long') as HTMLIFrameElement
    post(frame.contentWindow, pick(pickerMeta(frame), 'p'))

    expect(screen.getByTestId('artifact-note-count').textContent).toBe(`0/${ARTIFACT_NOTE_MAX_CHARS}`)
    const long = 'a'.repeat(ARTIFACT_NOTE_MAX_CHARS + 1)
    const box = screen.getByRole('textbox', { name: 'Describe the edit…' }) as HTMLTextAreaElement
    fireEvent.change(box, { target: { value: long } })

    expect(screen.getByTestId('artifact-note-count').textContent).toBe(`2001/${ARTIFACT_NOTE_MAX_CHARS}`)
    expect(box.getAttribute('aria-invalid')).toBe('true')
    expect((screen.getByRole('button', { name: 'Add note' }) as HTMLButtonElement).disabled).toBe(true)
    fireEvent.keyDown(box, { ctrlKey: true, key: 'Enter' })
    expect(box.value).toBe(long)
    expect($artifactNotes.get()[artifactId]).toBeUndefined()
    // The store refuses too, instead of slicing to the limit.
    const rect = { height: 1, width: 1, x: 0, y: 0 }
    expect(
      addArtifactNote({
        artifactId,
        kind: 'element',
        label: 'p',
        note: long,
        quote: '',
        rect,
        versionHash: 'h',
        versionNumber: 1
      })
    ).toBeNull()

    fireEvent.change(box, { target: { value: long.slice(1) } })
    fireEvent.click(screen.getByRole('button', { name: 'Add note' }))
    expect($artifactNotes.get()[artifactId]![0]!.note).toHaveLength(ARTIFACT_NOTE_MAX_CHARS)
  })
})
