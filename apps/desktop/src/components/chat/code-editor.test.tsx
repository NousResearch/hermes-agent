import { act, render, waitFor } from '@testing-library/react'
import { createRef, useImperativeHandle } from 'react'
import { describe, expect, it, vi } from 'vitest'

import type { CodeEditorApi, CodeEditorProps } from './code-editor-impl'

const setCursor = vi.fn()
const focus = vi.fn()
let resolveChunk!: () => void
const chunkGate = new Promise<void>(resolve => {
  resolveChunk = resolve
})

vi.mock('./code-editor-impl', async () => {
  await chunkGate

  return {
    CodeEditor: ({ apiRef }: CodeEditorProps) => {
      useImperativeHandle(apiRef, () => ({ focus, formatJson: () => ({ ok: true }), setCursor }), [])

      return <div data-testid="real-editor" />
    }
  }
})

import { CodeEditor } from './code-editor'

describe('CodeEditor lazy wrapper', () => {
  it('replays setCursor and focus called before the lazy chunk resolves', async () => {
    const apiRef = createRef<CodeEditorApi>()
    render(<CodeEditor apiRef={apiRef} filePath="test.json" initialValue="hello world" onChange={vi.fn()} />)

    expect(apiRef.current).not.toBeNull()
    apiRef.current!.setCursor(42)
    apiRef.current!.focus()
    expect(setCursor).not.toHaveBeenCalled()

    await act(async () => {
      resolveChunk()
      await chunkGate
    })

    await waitFor(() => expect(setCursor).toHaveBeenCalledWith(42))
    expect(focus).toHaveBeenCalledTimes(1)
  })
})
