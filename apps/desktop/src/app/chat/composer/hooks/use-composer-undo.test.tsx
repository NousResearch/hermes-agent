import { render } from '@testing-library/react'
import { createRef, type RefObject } from 'react'
import { describe, expect, it, vi } from 'vitest'

import { placeCaretAtEnd } from '../test-utils'

import { useComposerUndo } from './use-composer-undo'

/** Mount the hook against a real contentEditable, exposing its API. */
function mountUndo(editorRef: RefObject<HTMLDivElement | null>, onSync: () => string) {
  const api: { current: ReturnType<typeof useComposerUndo> | null } = { current: null }

  const Harness = () => {
    // Assigned during render on purpose: the tests drive the API imperatively
    // right after mount, and this is a harness, not app state.
    api.current = useComposerUndo({ editorRef, syncDraftFromEditor: onSync })

    return null
  }

  const view = render(<Harness />)

  return { api, view }
}

function makeEditor(text: string) {
  const editor = document.createElement('div')
  editor.contentEditable = 'true'
  // jsdom only focuses a contentEditable div when it's explicitly focusable;
  // the real editor is reachable via the composer's focus bus.
  editor.tabIndex = 0
  editor.append(document.createTextNode(text))
  document.body.append(editor)

  const ref = createRef<HTMLDivElement>() as RefObject<HTMLDivElement | null>
  ref.current = editor

  return { editor, ref }
}

describe('useComposerUndo', () => {
  it('restores the pre-edit text, which is what a paste destroyed', () => {
    const { editor, ref } = makeEditor('before')
    placeCaretAtEnd(editor)

    const { api, view } = mountUndo(ref, () => editor.textContent || '')

    // Bank, then simulate the Range-based paste that Chromium never records.
    api.current!.recordUndoPoint()
    editor.append(document.createTextNode(' PASTED'))
    expect(editor.textContent).toBe('before PASTED')

    api.current!.undo()
    expect(editor.textContent).toBe('before')

    api.current!.redo()
    expect(editor.textContent).toBe('before PASTED')

    view.unmount()
    editor.remove()
  })

  it('withUndoPoint banks only when the edit actually ran', () => {
    const { editor, ref } = makeEditor('text')
    placeCaretAtEnd(editor)

    const { api, view } = mountUndo(ref, () => editor.textContent || '')

    // A guard that declines must not consume an undo slot.
    expect(api.current!.withUndoPoint(() => false)).toBe(false)
    expect(api.current!.undo()).toBe(false)

    expect(
      api.current!.withUndoPoint(beforeEdit => {
        beforeEdit()
        editor.append(document.createTextNode('!'))

        return true
      })
    ).toBe(true)

    api.current!.undo()
    expect(editor.textContent).toBe('text')

    view.unmount()
    editor.remove()
  })

  it('withUndoPoint reads the draft only for an edit that will run', () => {
    const { editor, ref } = makeEditor('text')
    placeCaretAtEnd(editor)

    const { api, view } = mountUndo(ref, () => editor.textContent || '')
    const getSelection = vi.spyOn(window, 'getSelection')

    // Plain Space, Backspace and Delete all end up here.
    api.current!.withUndoPoint(() => false)
    expect(getSelection).not.toHaveBeenCalled()

    // Two attempts can share one undo point: the first snapshot is the one kept.
    api.current!.withUndoPoint(beforeEdit => {
      beforeEdit()
      beforeEdit()
      editor.append('!')

      return true
    })
    expect(getSelection).toHaveBeenCalledTimes(1)
    getSelection.mockRestore()

    view.unmount()
    editor.remove()
  })

  it('a declined edit keeps the redo stack', () => {
    const { editor, ref } = makeEditor('one')
    placeCaretAtEnd(editor)

    const { api, view } = mountUndo(ref, () => editor.textContent || '')

    api.current!.recordUndoPoint()
    editor.append(' two')
    api.current!.undo()
    expect(editor.textContent).toBe('one')

    // Banked, then declined (a chip insert whose range could not be resolved).
    api.current!.withUndoPoint(beforeEdit => {
      beforeEdit()

      return false
    })
    api.current!.redo()
    expect(editor.textContent).toBe('one two')

    view.unmount()
    editor.remove()
  })

  it('claims a native historyUndo aimed at the focused editor', () => {
    const { editor, ref } = makeEditor('kept')
    editor.focus()
    placeCaretAtEnd(editor)

    const { api, view } = mountUndo(ref, () => editor.textContent || '')

    api.current!.recordUndoPoint()
    editor.append(document.createTextNode(' extra'))

    // What Electron's Edit menu `{ role: 'undo' }` produces.
    const event = new InputEvent('beforeinput', { bubbles: true, cancelable: true, inputType: 'historyUndo' })
    editor.dispatchEvent(event)

    expect(event.defaultPrevented).toBe(true)
    expect(editor.textContent).toBe('kept')

    view.unmount()
    editor.remove()
  })

  it('ignores a historyUndo while another editor holds focus', () => {
    const { editor, ref } = makeEditor('mine')
    const { editor: other } = makeEditor('theirs')

    other.focus()

    const { api, view } = mountUndo(ref, () => editor.textContent || '')

    api.current!.recordUndoPoint()
    editor.append(document.createTextNode(' changed'))

    const event = new InputEvent('beforeinput', { bubbles: true, cancelable: true, inputType: 'historyUndo' })
    other.dispatchEvent(event)

    // Not ours to claim — the other surface keeps its native behavior.
    expect(event.defaultPrevented).toBe(false)
    expect(editor.textContent).toBe('mine changed')

    view.unmount()
    editor.remove()
    other.remove()
  })

  it('keeps two mounted composers independent', () => {
    const { editor: main, ref: mainRef } = makeEditor('main')
    const { editor: edit, ref: editRef } = makeEditor('edit')

    const mainUndo = mountUndo(mainRef, () => main.textContent || '')
    const editUndo = mountUndo(editRef, () => edit.textContent || '')

    mainUndo.api.current!.recordUndoPoint()
    main.append(document.createTextNode(' typed'))

    // Undoing in the edit composer must not touch the main composer's text.
    editUndo.api.current!.undo()
    expect(main.textContent).toBe('main typed')

    mainUndo.api.current!.undo()
    expect(main.textContent).toBe('main')
    expect(edit.textContent).toBe('edit')

    mainUndo.view.unmount()
    editUndo.view.unmount()
    main.remove()
    edit.remove()
  })

  it('reset drops history so undo cannot cross a draft swap', () => {
    const { editor, ref } = makeEditor('session A')
    placeCaretAtEnd(editor)

    const { api, view } = mountUndo(ref, () => editor.textContent || '')

    api.current!.recordUndoPoint()
    editor.append(document.createTextNode(' edited'))
    api.current!.resetUndoHistory()

    expect(api.current!.undo()).toBe(false)
    expect(editor.textContent).toBe('session A edited')

    view.unmount()
    editor.remove()
  })

  it('reads the caret once for a burst of typing, not on every keystroke', () => {
    const { editor, ref } = makeEditor('draft')
    placeCaretAtEnd(editor)

    const { api, view } = mountUndo(ref, () => editor.textContent || '')
    const getSelection = vi.spyOn(window, 'getSelection')

    for (const char of 'twenty typed keys!!!') {
      api.current!.recordUndoPoint({ coalesce: true })
      editor.append(char)
    }

    expect(getSelection).toHaveBeenCalledTimes(1)
    getSelection.mockRestore()

    // The one banked snapshot is still the state before the burst.
    api.current!.undo()
    expect(editor.textContent).toBe('draft')

    view.unmount()
    editor.remove()
  })
})
