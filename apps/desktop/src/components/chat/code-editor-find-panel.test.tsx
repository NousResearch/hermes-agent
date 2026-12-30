import { undo } from '@codemirror/commands'
import { searchPanelOpen } from '@codemirror/search'
import { EditorSelection } from '@codemirror/state'
import { EditorView } from '@codemirror/view'
import { act, cleanup, fireEvent, render, renderHook, screen } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { useKeybinds } from '@/app/hooks/use-keybinds'
import { FindBar } from '@/components/find-bar'
import { $findInPage, closeFindBar, openFindBar } from '@/store/find-in-page'
import { $reviewOpen } from '@/store/review'

import { CodeEditor } from './code-editor'

vi.mock('@/themes/context', () => ({ useTheme: () => ({ resolvedMode: 'light', setMode: vi.fn() }) }))

const deps = {
  archiveSelectedSession: vi.fn(),
  openNewSessionTab: vi.fn(),
  requestGateway: vi.fn(),
  startFreshSession: vi.fn(),
  toggleCommandCenter: vi.fn(),
  toggleSelectedPin: vi.fn()
}

const onCancel = vi.fn()
const onChange = vi.fn()

function mount(initialValue: string): EditorView {
  const wrapper = ({ children }: { children: ReactNode }) => <MemoryRouter>{children}</MemoryRouter>
  renderHook(() => useKeybinds(deps), { wrapper })
  render(<CodeEditor filePath="/work/long.py" initialValue={initialValue} onCancel={onCancel} onChange={onChange} />)

  return EditorView.findFromDOM(screen.getByRole('textbox', { name: 'long.py' }))!
}

const press = (key: string, init: KeyboardEventInit = {}) =>
  fireEvent.keyDown(window.document.activeElement!, {
    code: key.length === 1 ? `Key${key.toUpperCase()}` : key,
    key,
    ...init
  })

const ctrl = { ctrlKey: true }
const count = () => window.document.querySelector('[data-slot="code-editor-match-count"]')?.textContent
const find = (value: string) => fireEvent.change(screen.getByRole('textbox', { name: 'Find' }), { target: { value } })
const selected = (view: EditorView) => view.state.sliceDoc(view.state.selection.main.from, view.state.selection.main.to)

// jsdom has no text layout, and CodeMirror measures on the first frame it gets.
beforeEach(() => {
  Object.defineProperty(Range.prototype, 'getClientRects', { configurable: true, value: () => [] })
})

afterEach(() => {
  cleanup()
  closeFindBar()
  vi.clearAllMocks()
  Reflect.deleteProperty(Range.prototype, 'getClientRects')
})

describe('find in the file editor', () => {
  it('searches the whole file, not the drawn lines, and Escape puts it away before it cancels the edit', () => {
    const view = mount(Array.from({ length: 1200 }, (_, i) => `def fn_${i}(): pass`).join('\n'))

    press('f', ctrl)
    expect($findInPage.get().active).toBe(false)
    find('fn_119')
    expect(count()).toBe('1/11')

    press('Enter', { shiftKey: true })
    expect(view.state.doc.lineAt(view.state.selection.main.from).number).toBe(1200)
    press('g', ctrl)
    expect(count()).toBe('1/11')
    expect($reviewOpen.get()).toBe(false)

    press('Escape')
    expect(screen.queryByRole('textbox', { name: 'Find' })).toBeNull()
    expect(onCancel).not.toHaveBeenCalled()
    act(() => view.dispatch({ selection: { anchor: 0 } }))
    press('Escape')
    expect(onCancel).toHaveBeenCalledOnce()
  })

  it('replaces with a capture group in one undo step and leaves other line endings alone', () => {
    const view = mount('a_1 = 1\r\nkeep\na_2 = 2\r\n')

    press('h', ctrl)
    fireEvent.click(screen.getByRole('button', { name: 'Regular expression' }))
    find('a_(')
    expect(count()).toBe('Invalid')
    find('^')
    press('Enter')
    press('Enter')
    expect(count()).toBe('3/4')

    find('a_(\\d)')
    fireEvent.change(screen.getByRole('textbox', { name: 'Replace with' }), { target: { value: 'b$1' } })
    fireEvent.click(screen.getByRole('button', { name: 'Replace all' }))
    expect(onChange).toHaveBeenLastCalledWith('b1 = 1\r\nkeep\nb2 = 2\r\n')
    act(() => void undo(view))
    expect(onChange).toHaveBeenLastCalledWith('a_1 = 1\r\nkeep\na_2 = 2\r\n')
  })

  it('leaves a group that matched nothing empty, for one match and for all', () => {
    const view = mount('old_name\nold_name2\nold_name')

    press('h', ctrl)
    fireEvent.click(screen.getByRole('button', { name: 'Regular expression' }))
    find('old_name(\\d)?')
    fireEvent.change(screen.getByRole('textbox', { name: 'Replace with' }), { target: { value: '$&:new$1$$\\t' } })
    fireEvent.click(screen.getByRole('button', { name: 'Replace' }))
    expect(view.state.doc.line(1).text).toBe('old_name:new$\t')
    view.dispatch({ changes: { from: 0, insert: 'old_name', to: view.state.doc.line(1).to } })
    fireEvent.click(screen.getByRole('button', { name: 'Replace all' }))
    expect(view.state.doc.toString()).toBe('old_name:new$\t\nold_name2:new2$\t\nold_name:new$\t')
  })

  it('moves on after replacing an empty match, and steps only to matches it counts', () => {
    const view = mount('a\na\na\na\na')

    press('h', ctrl)
    fireEvent.click(screen.getByRole('button', { name: 'Regular expression' }))
    find('a\\na')
    press('Enter')
    expect(count()).toBe('2/2')

    find('$')
    fireEvent.change(screen.getByRole('textbox', { name: 'Replace with' }), { target: { value: ';' } })
    act(() => view.dispatch({ selection: { anchor: 1 } }))
    fireEvent.click(screen.getByRole('button', { name: 'Replace' }))
    fireEvent.click(screen.getByRole('button', { name: 'Replace' }))
    expect(view.state.doc.toString()).toBe('a;\na;\na\na\na')
  })

  it('answers its own keys while the page find bar is open too', () => {
    const view = mount('one one one')
    render(
      <MemoryRouter>
        <FindBar />
      </MemoryRouter>
    )

    press('f', ctrl)
    find('one')
    act(() => openFindBar())
    act(() => screen.getByRole('textbox', { name: 'Find' }).focus())

    press('g', ctrl)
    expect(count()).toBe('2/3')
    press('Escape')
    expect(searchPanelOpen(view.state)).toBe(false)
    expect($findInPage.get().active).toBe(true)
  })

  it('treats plain text and its replacement literally', () => {
    const view = mount('cost $& (x) cost')

    press('h', ctrl)
    find('$& (x)')
    fireEvent.change(screen.getByRole('textbox', { name: 'Replace with' }), { target: { value: '$1\\n' } })
    fireEvent.click(screen.getByRole('button', { name: 'Replace' }))
    expect(view.state.doc.toString()).toBe('cost $1\\n cost')
  })

  it('finds a line start mid-line only where a line starts', () => {
    const view = mount('  x  y\n  z')
    act(() => view.dispatch({ selection: EditorSelection.cursor(3) }))

    press('f', ctrl)
    fireEvent.click(screen.getByRole('button', { name: 'Regular expression' }))
    find('^\\s+\\S')
    expect(selected(view)).toBe('  z')
  })

  it('selects the next occurrence and goes to a line', () => {
    const view = mount('one two\none two\none two')

    press('d', ctrl)
    press('d', ctrl)
    expect(view.state.selection.ranges).toHaveLength(2)

    press('g', { altKey: true })
    const prompt = screen.getByRole('textbox', { name: /Go to line/ })
    fireEvent.change(prompt, { target: { value: '3:5' } })
    press('Enter')
    expect(view.state.selection.main.head).toBe(view.state.doc.line(3).from + 4)
    expect(view.hasFocus).toBe(true)
  })
})
