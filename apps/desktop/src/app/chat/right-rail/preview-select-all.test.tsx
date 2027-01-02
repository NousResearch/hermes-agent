import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { createPortal } from 'react-dom'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { ArtifactRecord } from '@/app/artifacts/artifact-utils'
import { resolveDomTarget } from '@/app/context-menu/target'
import { FilePreviewView } from '@/app/library/library-file-view'

import { MarkdownPreview, PreviewSelectAllScroller, SourceView } from './preview-file'
import { usePreviewSelectAll } from './preview-select-all'

vi.mock('@/components/chat/shiki-highlighter', () => ({
  LazyShiki: ({ code }: { code: string }) => <pre>{code}</pre>
}))

vi.mock('@/lib/desktop-fs', () => ({
  readDesktopFileText: vi.fn(async () => ({ text: '# Library note\n\nLibrary body text' }))
}))

afterEach(() => {
  cleanup()
  window.getSelection()?.removeAllRanges()
  delete (window as { hermesDesktop?: unknown }).hermesDesktop
})

// jsdom doesn't move focus on mousedown; Chromium focuses the nearest focusable
// ancestor of the press target, so emulate exactly that rule.
function click(node: HTMLElement, button = 0) {
  fireEvent.mouseDown(node, { button })
  ;(node.closest('a[href], input, textarea, select, button, [tabindex]') as HTMLElement | null)?.focus()
  fireEvent.mouseUp(node, { button })
}

function pressSelectAll(modifier: 'ctrlKey' | 'metaKey', target = window.document.activeElement!) {
  // Returns false when the handler claimed it (the browser's select-all is cancelled).
  return fireEvent.keyDown(target, { code: 'KeyA', key: 'a', [modifier]: true })
}

function selectionInside(node: Element) {
  const selection = window.getSelection()!

  return !selection.isCollapsed && node.contains(selection.anchorNode) && node.contains(selection.focusNode)
}

// A DataTransfer stand-in that keeps what was written, like the real clipboard.
function clipboard(initial: Record<string, string> = {}) {
  const data = new Map(Object.entries(initial))

  return {
    data,
    clipboardData: {
      clearData: () => data.clear(),
      getData: (type: string) => data.get(type) ?? '',
      setData: (type: string, value: string) => void data.set(type, value)
    }
  }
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

function RenderedMarkdown({ text }: { text: string }) {
  // The rendered-mode scroll container of LocalFilePreview.
  return (
    <PreviewSelectAllScroller className="min-h-0 flex-1 overflow-auto">
      <MarkdownPreview text={text} />
    </PreviewSelectAllScroller>
  )
}

const LONG_SOURCE = ['first line', '', '', ...Array.from({ length: 1600 }, (_, n) => `source line ${n + 1}`)].join('\n')

function renderLongSource() {
  const { container } = render(
    <Chrome>
      <SourceView filePath="/workspace/prompt.txt" language="text" text={LONG_SOURCE} />
    </Chrome>
  )

  // Windowed: the DOM only holds the first rows.
  expect(container.textContent).not.toContain('source line 1600')
  const line = container.querySelector('.preview-source-code pre') as HTMLElement
  const body = line.closest('[data-preview-body]') as HTMLElement

  return { body, line }
}

describe('file preview ⌘A / Ctrl+A', () => {
  it.each(['metaKey', 'ctrlKey'] as const)('selects only the rendered Markdown body (%s)', modifier => {
    render(
      <Chrome>
        <RenderedMarkdown text={'# Prompt file\n\nRendered file body\n\n- item one'} />
      </Chrome>
    )

    screen.getByRole('textbox', { name: 'Composer' }).focus()
    const paragraph = screen.getByText('Rendered file body')
    const body = paragraph.closest('[data-preview-body]')!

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

  it('scopes select-all from the empty space around rendered Markdown, keeping heading-link markup', () => {
    render(
      <Chrome>
        <RenderedMarkdown text="Short note" />
      </Chrome>
    )

    const content = screen.getByText('Short note').closest('[data-preview-markdown]')!
    const scroller = content.parentElement!

    // A press in the margin lands on the scroll container, not the centered content.
    click(scroller)
    expect(window.document.activeElement).toBe(scroller)
    expect(pressSelectAll('metaKey')).toBe(false)
    expect(window.getSelection()!.toString()).toContain('Short note')
    expect(window.getSelection()!.toString()).not.toContain('Chat transcript')
  })

  it('selects only the source body and copies the whole windowed buffer, empty lines included', () => {
    const { body, line } = renderLongSource()

    click(line)
    expect(window.document.activeElement).toBe(body)
    expect(pressSelectAll('metaKey')).toBe(false)
    expect(selectionInside(body)).toBe(true)
    expect(window.getSelection()!.toString()).not.toContain('Chat transcript')

    // The capture-phase colour guard may already have written partial HTML.
    const copied = clipboard({ 'text/html': '<pre>first line</pre>', 'text/plain': 'first line' })
    expect(fireEvent.copy(body, copied)).toBe(false)
    expect(copied.data.get('text/plain')).toBe(LONG_SOURCE)
    expect(copied.data.has('text/html')).toBe(false)

    // A fresh press-drag selection is the user's own: native copy, not the buffer.
    click(line)
    const partial = window.document.createRange()
    partial.setStart(line.firstChild!, 0)
    partial.setEnd(line.firstChild!, 5)
    window.getSelection()!.removeAllRanges()
    window.getSelection()!.addRange(partial)
    const native = clipboard()
    expect(fireEvent.copy(body, native)).toBe(true)
    expect(native.data.size).toBe(0)
  })

  it('keeps the full buffer through right-clicks, scrollbar presses and Shift chords that leave the selection', () => {
    const { body, line } = renderLongSource()

    click(line)
    pressSelectAll('ctrlKey')

    click(line, 2) // right-click on the selection
    fireEvent.mouseDown(body, { button: 0 }) // scrollbar press: the target is the scroller itself
    fireEvent.keyDown(body, { code: 'KeyX', key: 'X', shiftKey: true })

    const copied = clipboard()
    expect(fireEvent.copy(body, copied)).toBe(false)
    expect(copied.data.get('text/plain')).toBe(LONG_SOURCE)

    // The context menu's Copy reads the same full buffer, untrimmed.
    expect(resolveDomTarget(line).selectionText).toBe(LONG_SOURCE)
  })

  it('drops back to the native copy once the selection no longer spans the body', () => {
    const { body, line } = renderLongSource()

    click(line)
    pressSelectAll('metaKey')
    // Shift+Arrow shrinks a non-editable selection from its focus end.
    window.getSelection()!.extend(line.firstChild!, 3)

    const native = clipboard()
    expect(fireEvent.copy(body, native)).toBe(true)
    expect(native.data.size).toBe(0)
    expect(resolveDomTarget(line).selectionText).not.toBe(LONG_SOURCE)
  })

  it('copies the current buffer when the text changes under an intact select-all', () => {
    const { container, rerender } = render(<SourceView language="text" text={LONG_SOURCE} />)
    const body = container.querySelector('[data-preview-body]') as HTMLElement

    body.focus()
    pressSelectAll('metaKey')
    const updated = `${LONG_SOURCE}\nappended line`
    rerender(<SourceView language="text" text={updated} />)

    const copied = clipboard()
    fireEvent.copy(body, copied)
    expect(copied.data.get('text/plain')).toBe(updated)
  })

  it('leaves select-all native outside the preview', () => {
    render(
      <Chrome>
        <RenderedMarkdown text="Rendered file body" />
      </Chrome>
    )

    screen.getByRole('textbox', { name: 'Composer' }).focus()
    expect(pressSelectAll('metaKey')).toBe(true)
  })

  it('leaves links focusable and still scopes select-all to the body from them', () => {
    render(
      <Chrome>
        <RenderedMarkdown text="See [the docs](#docs) here" />
      </Chrome>
    )

    const link = screen.getByRole('link', { name: 'the docs' })
    click(link)
    expect(window.document.activeElement).toBe(link)
    expect(pressSelectAll('ctrlKey')).toBe(false)
    expect(selectionInside(link.closest('[data-preview-body]')!)).toBe(true)
  })
})

describe('Library Markdown preview ⌘A / Ctrl+A', () => {
  const item = {
    kind: 'file',
    sessionId: 's1',
    value: '/notes/library.md',
    label: 'library.md',
    timestamp: 0
  } as ArtifactRecord

  async function renderLibrary() {
    render(
      <Chrome>
        <FilePreviewView
          backLabel="Back"
          chats={{}}
          index={0}
          items={[item]}
          onBack={() => undefined}
          onDownload={() => undefined}
          onIndex={() => undefined}
          onOpenChat={() => undefined}
          onOpenExternal={() => undefined}
        />
      </Chrome>
    )

    await screen.findByText('Library body text')
  }

  it('scopes select-all from the stage padding around rendered Markdown', async () => {
    await renderLibrary()
    const stage = screen.getByText('Library body text').closest('.library-markdown-stage') as HTMLElement

    click(stage)
    expect(window.document.activeElement).toBe(stage)
    expect(pressSelectAll('metaKey')).toBe(false)
    expect(window.getSelection()!.toString()).toContain('Library body text')
    expect(window.getSelection()!.toString()).not.toContain('Chat transcript')
  })

  it('scopes select-all in Source mode', async () => {
    await renderLibrary()
    fireEvent.click(screen.getByRole('button', { name: 'Source' }))
    const source = screen.getByText(/# Library note/)

    click(source)
    expect(pressSelectAll('ctrlKey')).toBe(false)
    expect(window.getSelection()!.toString()).toContain('# Library note')
    expect(window.getSelection()!.toString()).not.toContain('Sidebar')
  })
})

function PortaledViewer() {
  return (
    <div {...usePreviewSelectAll()}>
      <p>Text behind the dialog</p>
      {createPortal(
        <div aria-modal="true" role="dialog">
          <button type="button">Zoomed diagram</button>
        </div>,
        window.document.body
      )}
    </div>
  )
}

describe('portaled children of a preview body', () => {
  it('do not select the preview behind an open viewer dialog', () => {
    render(<PortaledViewer />)
    const viewerButton = screen.getByRole('button', { name: 'Zoomed diagram' })

    viewerButton.focus()
    expect(pressSelectAll('metaKey')).toBe(true)
    expect(selectionInside(screen.getByText('Text behind the dialog').parentElement!)).toBe(false)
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

describe('macOS Edit → Select All bridge', () => {
  function installBridge() {
    const setPreviewSelectAllActive = vi.fn()
    let command: (() => void) | undefined

    const onPreviewSelectAll = vi.fn((callback: () => void) => {
      command = callback

      return () => {
        command = undefined
      }
    })

    ;(window as { hermesDesktop?: unknown }).hermesDesktop = { onPreviewSelectAll, setPreviewSelectAllActive }

    return {
      onPreviewSelectAll,
      runCommand: () => act(() => command?.()),
      setPreviewSelectAllActive,
      subscribed: () => !!command
    }
  }

  it('claims the menu command only while focus is in a preview body, and scopes it there', () => {
    const bridge = installBridge()
    const { unmount } = render(
      <Chrome>
        <FieldsInBody />
      </Chrome>
    )
    const body = screen.getByText('Body text').closest('[data-preview-body]') as HTMLElement

    act(() => body.focus())
    expect(bridge.setPreviewSelectAllActive).toHaveBeenLastCalledWith(true)
    bridge.runCommand()
    expect(selectionInside(body)).toBe(true)
    expect(window.getSelection()!.toString()).not.toContain('Chat transcript')

    // A field inside the body keeps its native select-all.
    act(() => screen.getByRole('textbox', { name: 'Find' }).focus())
    expect(bridge.setPreviewSelectAllActive).toHaveBeenLastCalledWith(false)

    act(() => screen.getByRole('textbox', { name: 'Composer' }).focus())
    expect(bridge.setPreviewSelectAllActive).toHaveBeenLastCalledWith(false)

    unmount()
    expect(bridge.setPreviewSelectAllActive).toHaveBeenLastCalledWith(false)
    expect(bridge.subscribed()).toBe(false)
  })

  it('subscribes once however many preview bodies are mounted', () => {
    const bridge = installBridge()
    const { unmount } = render(
      <>
        <FieldsInBody />
        <FieldsInBody />
      </>
    )

    expect(bridge.onPreviewSelectAll).toHaveBeenCalledTimes(1)
    unmount()
    expect(bridge.subscribed()).toBe(false)
  })
})
