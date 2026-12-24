import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { MarkdownPreview, SourceView } from './preview-file'
import { usePreviewSelectAll } from './preview-select-all'

vi.mock('@/components/chat/shiki-highlighter', () => ({
  LazyShiki: ({ code }: { code: string }) => <pre>{code}</pre>
}))

afterEach(() => {
  cleanup()
  window.getSelection()?.removeAllRanges()
})

// jsdom doesn't move focus on mousedown; Chromium focuses the nearest focusable
// ancestor of the press target, so emulate exactly that rule.
function click(node: HTMLElement) {
  fireEvent.mouseDown(node, { button: 0 })
  ;(node.closest('a[href], input, textarea, select, button, [tabindex]') as HTMLElement | null)?.focus()
  fireEvent.mouseUp(node, { button: 0 })
}

function pressSelectAll(modifier: 'ctrlKey' | 'metaKey') {
  // Returns false when the handler claimed it (the browser's select-all is cancelled).
  return fireEvent.keyDown(window.document.activeElement!, { code: 'KeyA', key: 'a', [modifier]: true })
}

function selectionInside(node: Element) {
  const selection = window.getSelection()!

  return !selection.isCollapsed && node.contains(selection.anchorNode) && node.contains(selection.focusNode)
}

function Chrome({ children }: { children: React.ReactNode }) {
  return (
    <>
      <nav>Sidebar session list</nav>
      <p>Chat transcript message</p>
      <textarea aria-label="Composer" defaultValue="chat draft" />
      <section>{children}</section>
    </>
  )
}

describe('file preview ⌘A / Ctrl+A', () => {
  it.each(['metaKey', 'ctrlKey'] as const)('selects only the rendered Markdown body (%s)', modifier => {
    render(
      <Chrome>
        <MarkdownPreview text={'# Prompt file\n\nRendered file body\n\n- item one'} />
      </Chrome>
    )

    screen.getByRole('textbox', { name: 'Composer' }).focus()
    const paragraph = screen.getByText('Rendered file body')
    const body = paragraph.closest('[data-preview-markdown]')!

    click(paragraph)
    expect(window.document.activeElement).toBe(body)
    expect(pressSelectAll(modifier)).toBe(false)
    expect(selectionInside(body)).toBe(true)

    const selected = window.getSelection()!.toString()
    expect(selected).toContain('Prompt file')
    expect(selected).toContain('item one')
    expect(selected).not.toContain('Chat transcript')
    expect(selected).not.toContain('Sidebar')
    expect(selected).not.toContain('chat draft')
  })

  it('selects only the source body and copies the whole windowed buffer, empty lines included', () => {
    const text = ['first line', '', '', ...Array.from({ length: 1600 }, (_, n) => `source line ${n + 1}`)].join('\n')
    const { container } = render(
      <Chrome>
        <SourceView filePath="/workspace/prompt.txt" language="text" text={text} />
      </Chrome>
    )

    // Windowed: the DOM only holds the first rows.
    expect(container.textContent).not.toContain('source line 1600')
    const line = container.querySelector('.preview-source-code pre') as HTMLElement
    const body = line.closest('[data-preview-body]')!

    click(line)
    expect(window.document.activeElement).toBe(body)
    expect(pressSelectAll('metaKey')).toBe(false)
    expect(selectionInside(body)).toBe(true)
    expect(window.getSelection()!.toString()).not.toContain('Chat transcript')

    const setData = vi.fn()
    expect(fireEvent.copy(body, { clipboardData: { setData } })).toBe(false)
    expect(setData).toHaveBeenCalledWith('text/plain', text)

    // A fresh press-drag selection is the user's own: native copy, not the buffer.
    click(line)
    const partial = window.document.createRange()
    partial.setStart(line.firstChild!, 0)
    partial.setEnd(line.firstChild!, 5)
    window.getSelection()!.removeAllRanges()
    window.getSelection()!.addRange(partial)
    const partialSetData = vi.fn()
    expect(fireEvent.copy(body, { clipboardData: { setData: partialSetData } })).toBe(true)
    expect(partialSetData).not.toHaveBeenCalled()
  })

  it('leaves select-all native outside the preview', () => {
    render(
      <Chrome>
        <MarkdownPreview text="Rendered file body" />
      </Chrome>
    )

    screen.getByRole('textbox', { name: 'Composer' }).focus()
    expect(pressSelectAll('metaKey')).toBe(true)
  })

  it('leaves links focusable and still scopes select-all to the body from them', () => {
    render(
      <Chrome>
        <MarkdownPreview text="See [the docs](#docs) here" />
      </Chrome>
    )

    const link = screen.getByRole('link', { name: 'the docs' })
    click(link)
    expect(window.document.activeElement).toBe(link)
    expect(pressSelectAll('ctrlKey')).toBe(false)
    expect(selectionInside(link.closest('[data-preview-body]')!)).toBe(true)
  })
})

function FieldsInBody() {
  return (
    <div {...usePreviewSelectAll()}>
      <p>Body text</p>
      <input aria-label="Find" defaultValue="needle" />
      <textarea aria-label="Note" defaultValue="note text" />
      <div aria-label="Inline editor" contentEditable role="textbox" suppressContentEditableWarning>
        editable
      </div>
    </div>
  )
}

describe('fields inside a preview body', () => {
  it.each(['Find', 'Note', 'Inline editor'])('keep native select-all in %s', name => {
    render(<FieldsInBody />)
    const field = screen.getByRole('textbox', { name })

    field.focus()
    expect(pressSelectAll('metaKey')).toBe(true)
    expect(pressSelectAll('ctrlKey')).toBe(true)
  })

  it('ignores select-all chords with extra modifiers or during IME composition', () => {
    render(<FieldsInBody />)
    const body = screen.getByText('Body text').closest('[data-preview-body]') as HTMLElement

    body.focus()
    expect(fireEvent.keyDown(body, { code: 'KeyA', key: 'A', metaKey: true, shiftKey: true })).toBe(true)
    expect(fireEvent.keyDown(body, { code: 'KeyA', isComposing: true, key: 'a', metaKey: true })).toBe(true)
  })
})
