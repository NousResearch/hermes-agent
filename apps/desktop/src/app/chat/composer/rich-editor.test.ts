// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { rememberDesktopCommandsCatalog } from '@/lib/desktop-slash-commands'

import { droppedFileInlineRefs, insertInlineRefsIntoEditor } from './inline-refs'
import {
  caretOffsetInEditor,
  caretRevealScrollTop,
  composerHtml,
  composerPlainText,
  deleteSelectionInEditor,
  editorUsesBlockLineBreaks,
  insertComposerContentsAtCaret,
  insertLineBreakAtCaret,
  normalizeComposerEditorDom,
  placeCaretAtOffset,
  placeCaretEnd,
  refChipElement,
  renderComposerContents,
  replaceBeforeCaret,
  RICH_INPUT_SLOT
} from './rich-editor'
import { placeCaretAtEnd } from './test-utils'

beforeEach(() => {
  rememberDesktopCommandsCatalog({
    commands: { '/goal': { argument_mode: 'mixed', desktop: null } }
  })
})

afterEach(() => {
  rememberDesktopCommandsCatalog(undefined)
})

describe('renderComposerContents', () => {
  it('gives chip HTML its own dir so a Latin ref cannot flip the draft', () => {
    const html = composerHtml('@file:`src/main.ts` שלום')

    expect(html).toContain('data-ref-kind="file"')
    expect(html).toMatch(/<span contenteditable="false" dir="auto"/)
  })

  it('renders refs and raw text without interpreting user text as HTML', () => {
    const editor = document.createElement('div')
    editor.dataset.slot = RICH_INPUT_SLOT

    renderComposerContents(editor, '@file:`<img src=x onerror=alert(1)>` <b>raw</b>')

    expect(editor.querySelector('img')).toBeNull()
    expect(editor.querySelector('b')).toBeNull()
    expect(editor.textContent).toContain('<img src=x onerror=alert(1)>')
    expect(editor.textContent).toContain('<b>raw</b>')
    expect(composerPlainText(editor)).toBe('@file:`<img src=x onerror=alert(1)>` <b>raw</b>')
  })

  it('hydrates a committed leading slash command back to its pill', () => {
    // Text-hydration parity with @ refs: a re-render from serialized text
    // (draft restore, undo, the trigger commit fallback) must not demote a
    // committed no-arg command chip to plain text.
    const editor = document.createElement('div')
    editor.dataset.slot = RICH_INPUT_SLOT

    renderComposerContents(editor, '/some-skill @folder:`Desktop` ')

    const pill = editor.querySelector('[data-slash-kind]')

    expect(pill?.getAttribute('data-ref-text')).toBe('/some-skill')
    expect(editor.querySelector('[data-ref-kind="folder"]')).not.toBeNull()
    expect(composerPlainText(editor)).toBe('/some-skill @folder:`Desktop` ')
  })

  it('keeps a still-typed leading slash token as editable text', () => {
    const editor = document.createElement('div')
    editor.dataset.slot = RICH_INPUT_SLOT

    // No trailing whitespace — not committed yet.
    renderComposerContents(editor, '/some-skil')

    expect(editor.querySelector('[data-slash-kind]')).toBeNull()
    expect(composerPlainText(editor)).toBe('/some-skil')
  })
})

describe('replaceBeforeCaret across split text nodes', () => {
  it('replaces a token that Chromium fragmented into multiple text nodes', () => {
    const editor = document.createElement('div')
    editor.dataset.slot = RICH_INPUT_SLOT
    editor.contentEditable = 'true'
    document.body.append(editor)
    editor.append(document.createTextNode('see @Desk'), document.createTextNode('top/'))

    const caret = document.createRange()
    caret.setStart(editor.lastChild!, 4)
    caret.collapse(true)
    const selection = window.getSelection()!
    selection.removeAllRanges()
    selection.addRange(caret)

    const fragment = document.createDocumentFragment()
    fragment.append(refChipElement('folder', '`Desktop`'), document.createTextNode(' '))

    // Token `@Desktop/` (9 chars) spans both text nodes.
    expect(replaceBeforeCaret(editor, 9, fragment)).toBe(true)
    expect(composerPlainText(editor)).toBe('see @folder:`Desktop` ')

    editor.remove()
  })

  it('refuses when a chip interrupts the span — the token is not contiguous text', () => {
    const editor = document.createElement('div')
    editor.dataset.slot = RICH_INPUT_SLOT
    editor.contentEditable = 'true'
    document.body.append(editor)
    editor.append(document.createTextNode('a'), refChipElement('file', '`x`'), document.createTextNode('bc'))

    const caret = document.createRange()
    caret.setStart(editor.lastChild!, 2)
    caret.collapse(true)
    const selection = window.getSelection()!
    selection.removeAllRanges()
    selection.addRange(caret)

    expect(replaceBeforeCaret(editor, 5, document.createDocumentFragment())).toBe(false)
    expect(composerPlainText(editor)).toBe('a@file:`x`bc')

    editor.remove()
  })
})

describe('normalizeComposerEditorDom', () => {
  it.each([
    [6, 6],
    [2, 12],
    [12, 2]
  ])('preserves selection %i → %i inside a native block wrapper', (anchor, focus) => {
    const editor = document.createElement('div')
    editor.dataset.slot = RICH_INPUT_SLOT
    editor.contentEditable = 'true'
    const wrapper = document.createElement('div')
    const text = document.createTextNode('still typing here')
    wrapper.append(text)
    editor.append(wrapper)
    document.body.append(editor)
    const selection = window.getSelection()!
    selection.setBaseAndExtent(text, anchor, text, focus)

    try {
      normalizeComposerEditorDom(editor)

      expect(composerPlainText(editor)).toBe('still typing here')
      expect(selection.anchorNode).toBe(text)
      expect(selection.anchorOffset).toBe(anchor)
      expect(selection.focusNode).toBe(text)
      expect(selection.focusOffset).toBe(focus)
    } finally {
      editor.remove()
    }
  })

  it('leaves another editor’s selection alone when normalizing a background draft', () => {
    const foreground = document.createElement('div')
    const text = document.createTextNode('foreground draft')
    foreground.append(text)
    const background = document.createElement('div')
    background.dataset.slot = RICH_INPUT_SLOT
    const wrapper = document.createElement('p')
    wrapper.textContent = 'background draft'
    background.append(wrapper)
    document.body.append(foreground, background)
    const selection = window.getSelection()!
    selection.setBaseAndExtent(text, 10, text, 3)

    try {
      normalizeComposerEditorDom(background)

      expect(composerPlainText(background)).toBe('background draft')
      expect(selection.anchorNode).toBe(text)
      expect(selection.anchorOffset).toBe(10)
      expect(selection.focusNode).toBe(text)
      expect(selection.focusOffset).toBe(3)
    } finally {
      foreground.remove()
      background.remove()
    }
  })

  // #139578: placeCaretEnd (selectNodeContents + collapse) and paste's
  // setStartAfter both leave the caret at the EDITOR's element position, not
  // inside a text node. The unwrap used to skip restoring those selections —
  // `wrapper.contains(editor)` is false — so the caret collapsed to offset 0
  // and the next paste inserted at the very beginning of the draft.
  it('restores an element-positioned caret after the wrapper instead of collapsing it to the editor start', () => {
    const editor = document.createElement('div')
    editor.dataset.slot = RICH_INPUT_SLOT
    editor.contentEditable = 'true'
    const wrapper = document.createElement('div')
    const first = document.createTextNode('still ')
    const second = document.createTextNode('typing here')
    wrapper.append(first, second)
    editor.append(wrapper)
    document.body.append(editor)
    const selection = window.getSelection()!
    // The editor's element end — offset 1 with the wrapper as its only child.
    selection.setBaseAndExtent(editor, 1, editor, 1)

    try {
      normalizeComposerEditorDom(editor)

      expect(composerPlainText(editor)).toBe('still typing here')
      expect(selection.anchorNode).toBe(editor)
      expect(selection.anchorOffset).toBe(editor.childNodes.length)
      expect(selection.focusNode).toBe(editor)
      expect(selection.focusOffset).toBe(editor.childNodes.length)
    } finally {
      editor.remove()
    }
  })

  it('keeps an element-positioned caret before the wrapper at the editor start', () => {
    const editor = document.createElement('div')
    editor.dataset.slot = RICH_INPUT_SLOT
    editor.contentEditable = 'true'
    const wrapper = document.createElement('div')
    const text = document.createTextNode('still typing here')
    wrapper.append(text)
    editor.append(wrapper)
    document.body.append(editor)
    const selection = window.getSelection()!
    selection.setBaseAndExtent(editor, 0, editor, 0)

    try {
      normalizeComposerEditorDom(editor)

      expect(composerPlainText(editor)).toBe('still typing here')
      expect(selection.anchorNode).toBe(editor)
      expect(selection.anchorOffset).toBe(0)
      expect(selection.focusNode).toBe(editor)
      expect(selection.focusOffset).toBe(0)
    } finally {
      editor.remove()
    }
  })

  it('restores a mixed selection with one endpoint at the editor and one inside the wrapper', () => {
    const editor = document.createElement('div')
    editor.dataset.slot = RICH_INPUT_SLOT
    editor.contentEditable = 'true'
    const wrapper = document.createElement('div')
    const text = document.createTextNode('still typing here')
    wrapper.append(text)
    editor.append(wrapper)
    document.body.append(editor)
    const selection = window.getSelection()!
    // anchor inside the text, focus at the editor's element end.
    selection.setBaseAndExtent(text, 6, editor, 1)

    try {
      normalizeComposerEditorDom(editor)

      expect(composerPlainText(editor)).toBe('still typing here')
      expect(selection.anchorNode).toBe(text)
      expect(selection.anchorOffset).toBe(6)
      expect(selection.focusNode).toBe(editor)
      expect(selection.focusOffset).toBe(editor.childNodes.length)
    } finally {
      editor.remove()
    }
  })

  // The user-visible #139578 flow end to end: a one-block draft with the caret
  // parked at the editor end (placeCaretEnd), the draft sync's normalize, then
  // a paste — every paste path (main composer, edit composer, large-paste
  // fallback) goes through insertComposerContentsAtCaret.
  it('pastes at the caret, not the draft start, after the draft sync unwraps a lone block', () => {
    const editor = document.createElement('div')
    editor.dataset.slot = RICH_INPUT_SLOT
    editor.contentEditable = 'true'
    editor.innerHTML = '<div>Please review this </div>'
    document.body.append(editor)

    try {
      editor.focus()
      placeCaretEnd(editor)
      normalizeComposerEditorDom(editor)
      insertComposerContentsAtCaret(editor, 'the PR diff')

      expect(composerPlainText(editor)).toBe('Please review this the PR diff')
    } finally {
      editor.remove()
    }
  })

  it('unwraps a single insertHTML wrapper div so plain text stays one line', () => {
    const editor = document.createElement('div')
    editor.dataset.slot = RICH_INPUT_SLOT
    editor.innerHTML = '<div><span data-ref-text="@file:`src/foo.ts`" contenteditable="false">foo.ts</span> </div>'

    normalizeComposerEditorDom(editor)

    expect(composerPlainText(editor)).toBe('@file:`src/foo.ts` ')
    expect(editor.querySelector(':scope > div')).toBeNull()
  })

  it('removes a trailing br after a ref chip', () => {
    const editor = document.createElement('div')
    editor.dataset.slot = RICH_INPUT_SLOT
    editor.append(refChipElement('file', '`src/foo.ts`'), document.createElement('br'))

    normalizeComposerEditorDom(editor)

    expect(composerPlainText(editor)).toBe('@file:`src/foo.ts`')
    expect(editor.querySelector('br')).toBeNull()
  })

  it('preserves a live caret anchored in an empty direct text node', () => {
    const editor = document.createElement('div')
    editor.dataset.slot = RICH_INPUT_SLOT
    editor.contentEditable = 'true'
    document.body.append(editor)

    const leadingLitter = document.createTextNode('')
    const caretContainer = document.createTextNode('')
    const trailingLitter = document.createTextNode('')
    editor.append(leadingLitter, refChipElement('file', '`src/foo.ts`'), caretContainer, trailingLitter)

    const caret = document.createRange()
    caret.setStart(caretContainer, 0)
    caret.collapse(true)

    const selection = window.getSelection()!
    selection.removeAllRanges()
    selection.addRange(caret)

    normalizeComposerEditorDom(editor)

    expect(leadingLitter.isConnected).toBe(false)
    expect(trailingLitter.isConnected).toBe(false)
    expect(caretContainer.isConnected).toBe(true)
    expect(editor.contains(selection.getRangeAt(0).startContainer)).toBe(true)
    expect(selection.getRangeAt(0).startContainer).toBe(caretContainer)
    expect(composerPlainText(editor)).toBe('@file:`src/foo.ts`')

    selection.removeAllRanges()
    editor.remove()
  })
})

describe('insertInlineRefsIntoEditor', () => {
  it('preserves literal punctuation on dropped paths through chip insertion and draft serialization', () => {
    const editor = document.createElement('div')
    editor.dataset.slot = RICH_INPUT_SLOT
    const refs = droppedFileInlineRefs([{ path: '/w/notes?' }, { path: '/w/v1.2!', isDirectory: true }], '/w')
    insertInlineRefsIntoEditor(editor, refs)
    expect(composerPlainText(editor)).toBe('@file:`notes?` @folder:`v1.2!` ')
  })

  it('separates a chip from the word the caret sits after', () => {
    const editor = document.createElement('div')
    editor.dataset.slot = RICH_INPUT_SLOT
    editor.append(document.createTextNode('review'))
    document.body.append(editor)
    placeCaretAtEnd(editor)

    expect(insertInlineRefsIntoEditor(editor, ['@file:`src/a.ts`'])).toBe('review @file:`src/a.ts` ')

    editor.remove()
  })

  it('does not double the space when one is already there', () => {
    const editor = document.createElement('div')
    editor.dataset.slot = RICH_INPUT_SLOT
    editor.append(document.createTextNode('review '))
    document.body.append(editor)
    placeCaretAtEnd(editor)

    expect(insertInlineRefsIntoEditor(editor, ['@file:`src/a.ts`'])).toBe('review @file:`src/a.ts` ')

    editor.remove()
  })
})

describe('insertComposerContentsAtCaret', () => {
  it('inserts multiline text as text nodes + br', () => {
    const editor = document.createElement('div')
    editor.dataset.slot = RICH_INPUT_SLOT
    document.body.append(editor)
    placeCaretAtEnd(editor)

    insertComposerContentsAtCaret(editor, 'one\ntwo\nthree')

    expect(editor.querySelectorAll('br').length).toBe(2)
    expect(composerPlainText(editor)).toBe('one\ntwo\nthree')

    editor.remove()
  })

  it('replaces the selected span', () => {
    const editor = document.createElement('div')
    editor.dataset.slot = RICH_INPUT_SLOT
    editor.textContent = 'abXYef'
    document.body.append(editor)

    const text = editor.firstChild!
    const selection = window.getSelection()!
    const range = document.createRange()

    range.setStart(text, 2)
    range.setEnd(text, 4)
    selection.removeAllRanges()
    selection.addRange(range)

    insertComposerContentsAtCaret(editor, 'cd')

    expect(composerPlainText(editor)).toBe('abcdef')

    editor.remove()
  })

  it('lands directives in the text as chips', () => {
    const editor = document.createElement('div')
    editor.dataset.slot = RICH_INPUT_SLOT
    document.body.append(editor)
    placeCaretAtEnd(editor)

    insertComposerContentsAtCaret(editor, 'read @url:`https://example.dev/a` now')

    expect(editor.querySelectorAll('[data-ref-kind="url"]').length).toBe(1)
    expect(editor.querySelector('[data-ref-kind="url"]')?.getAttribute('dir')).toBe('auto')
    expect(composerPlainText(editor)).toBe('read @url:`https://example.dev/a` now')

    editor.remove()
  })

  // A directive typed by hand chips; the same directive pasted has to chip too,
  // or copy/pasting a prompt silently drops every command in it.
  it('chips a pasted slash command, including one that ends the paste', () => {
    const editor = document.createElement('div')
    editor.dataset.slot = RICH_INPUT_SLOT
    document.body.append(editor)
    placeCaretAtEnd(editor)

    insertComposerContentsAtCaret(editor, '/some-skill')

    expect(editor.querySelector('[data-slash-kind]')?.getAttribute('data-ref-text')).toBe('/some-skill')
    expect(editor.querySelector('[data-slash-kind]')?.getAttribute('dir')).toBe('auto')
    // Committed pills carry the trailing space the typed path appends, so a
    // later full re-render doesn't read the token as half-typed.
    expect(composerPlainText(editor)).toBe('/some-skill ')

    editor.remove()
  })

  it('chips a skill named mid-paste alongside a ref', () => {
    const editor = document.createElement('div')
    editor.dataset.slot = RICH_INPUT_SLOT
    document.body.append(editor)
    placeCaretAtEnd(editor)

    insertComposerContentsAtCaret(editor, 'clean @file:`a.ts` with /some-skill then ship')

    expect(editor.querySelectorAll('[data-slash-kind]').length).toBe(1)
    expect(editor.querySelectorAll('[data-ref-kind="file"]').length).toBe(1)
    expect(composerPlainText(editor)).toBe('clean @file:`a.ts` with /some-skill then ship')

    editor.remove()
  })

  it('leaves a pasted path alone — /usr/local is not a command', () => {
    const editor = document.createElement('div')
    editor.dataset.slot = RICH_INPUT_SLOT
    document.body.append(editor)
    placeCaretAtEnd(editor)

    insertComposerContentsAtCaret(editor, 'see /usr/local/bin and /goal ship it')

    expect(editor.querySelector('[data-slash-kind]')).toBeNull()
    expect(composerPlainText(editor)).toBe('see /usr/local/bin and /goal ship it')

    editor.remove()
  })

  it('does not chip a command pasted against a word — foo/clean is not a command', () => {
    const editor = document.createElement('div')
    editor.dataset.slot = RICH_INPUT_SLOT
    editor.textContent = 'foo'
    document.body.append(editor)
    placeCaretAtEnd(editor)

    insertComposerContentsAtCaret(editor, '/some-skill')

    expect(editor.querySelector('[data-slash-kind]')).toBeNull()
    expect(composerPlainText(editor)).toBe('foo/some-skill')

    editor.remove()
  })

  it('chips a command pasted right after an existing chip', () => {
    const editor = document.createElement('div')
    editor.dataset.slot = RICH_INPUT_SLOT
    editor.append(refChipElement('file', '`a.ts`'))
    document.body.append(editor)
    placeCaretAtEnd(editor)

    insertComposerContentsAtCaret(editor, '/some-skill')

    expect(editor.querySelector('[data-slash-kind]')).not.toBeNull()

    editor.remove()
  })
})

describe('replaceBeforeCaret', () => {
  it('swaps the token before the caret and leaves the caret after the insert', () => {
    const editor = document.createElement('div')
    editor.dataset.slot = RICH_INPUT_SLOT
    editor.textContent = 'see foo'
    document.body.append(editor)

    const text = editor.firstChild!
    const selection = window.getSelection()!
    const range = document.createRange()

    range.setStart(text, 7)
    range.collapse(true)
    selection.removeAllRanges()
    selection.addRange(range)

    const fragment = document.createDocumentFragment()
    fragment.append(refChipElement('file', '`src/foo.ts`'), document.createTextNode(' '))

    expect(replaceBeforeCaret(editor, 3, fragment)).toBe(true)
    expect(composerPlainText(editor)).toBe('see @file:`src/foo.ts` ')
    expect(selection.getRangeAt(0).collapsed).toBe(true)

    editor.remove()
  })

  it('leaves the editor alone when the caret has no room for the token', () => {
    const editor = document.createElement('div')
    editor.dataset.slot = RICH_INPUT_SLOT
    editor.textContent = 'hi'
    document.body.append(editor)

    const selection = window.getSelection()!
    const range = document.createRange()

    range.setStart(editor.firstChild!, 2)
    range.collapse(true)
    selection.removeAllRanges()
    selection.addRange(range)

    const fragment = document.createDocumentFragment()
    fragment.append(document.createTextNode('x'))

    expect(replaceBeforeCaret(editor, 20, fragment)).toBe(false)
    expect(composerPlainText(editor)).toBe('hi')

    editor.remove()
  })
})

describe('deleteSelectionInEditor', () => {
  it('clears a non-collapsed range and leaves a collapsed caret', () => {
    const editor = document.createElement('div')
    editor.dataset.slot = RICH_INPUT_SLOT
    editor.textContent = 'hello world'
    document.body.append(editor)

    const selection = window.getSelection()!
    const range = document.createRange()

    range.selectNodeContents(editor)
    selection.removeAllRanges()
    selection.addRange(range)

    expect(deleteSelectionInEditor(editor)).toBe(true)
    expect(composerPlainText(editor)).toBe('')
    expect(selection.getRangeAt(0).collapsed).toBe(true)
    expect(deleteSelectionInEditor(editor)).toBe(false)

    editor.remove()
  })
})

describe('caret placement on a detached editor', () => {
  it('leaves the document selection alone instead of selecting into a detached node', () => {
    const attached = document.createElement('div')
    attached.textContent = 'visible composer'
    document.body.append(attached)
    placeCaretAtEnd(attached)

    const detached = document.createElement('div')
    detached.dataset.slot = RICH_INPUT_SLOT
    detached.textContent = 'unmounted composer'

    const selection = window.getSelection()
    const before = selection?.getRangeAt(0).startContainer

    expect(() => placeCaretEnd(detached)).not.toThrow()
    expect(() => placeCaretAtOffset(detached, 3)).not.toThrow()
    expect(selection?.rangeCount).toBe(1)
    expect(selection?.getRangeAt(0).startContainer).toBe(before)
    expect(detached.contains(selection?.anchorNode ?? null)).toBe(false)

    attached.remove()
  })
})

describe('normalizeComposerEditorDom — caret preservation', () => {
  it('re-establishes a caret anchored inside a removed phantom tail block', () => {
    const editor = document.createElement('div')
    editor.dataset.slot = RICH_INPUT_SLOT
    editor.contentEditable = 'true'
    editor.tabIndex = 0
    document.body.append(editor)
    editor.focus()

    expect(document.activeElement).toBe(editor)

    const text = document.createTextNode('hi')
    const tailBlock = document.createElement('div')

    tailBlock.append(document.createElement('br'))
    editor.append(text, tailBlock)

    const caret = document.createRange()
    caret.setStart(tailBlock, 0)
    caret.collapse(true)
    const selection = window.getSelection()!
    selection.removeAllRanges()
    selection.addRange(caret)

    normalizeComposerEditorDom(editor)

    expect(tailBlock.isConnected).toBe(false)
    expect(selection.isCollapsed).toBe(true)

    const range = selection.getRangeAt(0)
    expect(editor.contains(range.startContainer)).toBe(true)
    expect(range.startContainer).toBe(text)
    expect(range.startOffset).toBe(2)

    editor.remove()
  })

  it('leaves a still-valid selection untouched', () => {
    const editor = document.createElement('div')
    editor.dataset.slot = RICH_INPUT_SLOT
    editor.contentEditable = 'true'
    editor.tabIndex = 0
    document.body.append(editor)
    editor.focus()

    const br = document.createElement('br')
    editor.append(refChipElement('file', '`a.ts`'), br)

    const caret = document.createRange()
    caret.setStart(editor, 1)
    caret.collapse(true)
    const selection = window.getSelection()!
    selection.removeAllRanges()
    selection.addRange(caret)

    const offsetBefore = caretOffsetInEditor(editor)

    normalizeComposerEditorDom(editor)

    // The trailing <br> after a chip is gone — normalization did mutate — but
    // the selection was valid, so it must come through untouched.
    expect(editor.contains(br)).toBe(false)

    const range = selection.getRangeAt(0)
    expect(range.startContainer).toBe(editor)
    expect(range.startOffset).toBe(1)
    expect(caretOffsetInEditor(editor)).toBe(offsetBefore)

    editor.remove()
  })
})

describe('caretRevealScrollTop', () => {
  const viewport = { top: 100, bottom: 200 }

  it('leaves a visible caret alone', () => {
    expect(caretRevealScrollTop({ top: 120, bottom: 140 }, viewport, 50)).toBeNull()
  })

  it('scrolls down just far enough to show a caret below the viewport', () => {
    expect(caretRevealScrollTop({ top: 400, bottom: 420 }, viewport, 50)).toBe(270)
  })

  it('scrolls up just far enough to show a caret above the viewport', () => {
    expect(caretRevealScrollTop({ top: 60, bottom: 80 }, viewport, 50)).toBe(10)
  })
})

describe('caret reveal after programmatic inserts', () => {
  // jsdom has no layout: give the editor a 100px viewport and put every other
  // element (the caret probe) at `caretTop`, as a long insert would.
  function overflowingEditor(caretTop: number) {
    const editor = document.createElement('div')
    editor.dataset.slot = RICH_INPUT_SLOT
    document.body.append(editor)

    Object.defineProperty(editor, 'clientHeight', { configurable: true, value: 100 })
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
      const [top, bottom] = this === editor ? [0, 100] : [caretTop, caretTop + 20]

      return { bottom, height: bottom - top, left: 0, right: 0, top, width: 0, x: 0, y: top, toJSON: () => ({}) }
    })
    vi.spyOn(window, 'requestAnimationFrame').mockImplementation(callback => {
      callback(0)

      return 0
    })

    return editor
  }

  afterEach(() => {
    vi.restoreAllMocks()
    document.body.replaceChildren()
  })

  it('scrolls a long paste so the caret after it is visible', () => {
    const editor = overflowingEditor(480)
    placeCaretAtEnd(editor)

    insertComposerContentsAtCaret(editor, Array.from({ length: 30 }, (_, i) => `line ${i}`).join('\n'))

    expect(editor.scrollTop).toBe(400)
    expect(editor.querySelectorAll('span').length).toBe(0)
    expect(composerPlainText(editor)).toContain('line 29')
  })

  it('scrolls to the caret when a repaint parks it at the end (voice transcript)', () => {
    const editor = overflowingEditor(300)

    renderComposerContents(editor, Array.from({ length: 30 }, (_, i) => `said ${i}`).join('\n'))
    placeCaretEnd(editor)

    expect(editor.scrollTop).toBe(220)
    expect(composerPlainText(editor)).toContain('said 29')
  })
})

describe('WebKit line breaks — Safari stores Shift+Enter as a block', () => {
  // Chromium stores a line break as the inline <br> the editor is modelled on; WebKit
  // stores a block, which the cleanup reads as Chromium's junk (#152086). On WebKit the
  // editor inserts the break itself. navigator.vendor is the engine signal; jsdom ships
  // Safari's, so each test pins it.
  const originalVendor = Object.getOwnPropertyDescriptor(window.navigator, 'vendor')
  const vendor = (value: string) => {
    Object.defineProperty(window.navigator, 'vendor', { configurable: true, value })
  }

  function editorWith(html: string): HTMLElement {
    const editor = document.createElement('div')

    editor.dataset.slot = RICH_INPUT_SLOT
    editor.contentEditable = 'true'
    editor.innerHTML = html
    document.body.append(editor)

    return editor
  }

  function caretIsAt(node: Node, offset: number): boolean {
    const selection = window.getSelection()!

    return selection.isCollapsed && selection.anchorNode === node && selection.anchorOffset === offset
  }

  afterEach(() => {
    document.body.replaceChildren()

    if (originalVendor) {
      Object.defineProperty(window.navigator, 'vendor', originalVendor)
    } else {
      delete (window.navigator as { vendor?: string }).vendor
    }
  })

  it('recognises WebKit by its vendor string alone', () => {
    vendor('Apple Computer, Inc.')
    expect(editorUsesBlockLineBreaks()).toBe(true)

    vendor('Google LLC')
    expect(editorUsesBlockLineBreaks()).toBe(false)
  })

  it('ends a line with a pair of breaks, the caret between them', () => {
    // WebKit paints nothing for a lone trailing <br> and pulls the caret back in front of
    // it; the second break is the placeholder its own editing leaves, and draws no line.
    const editor = editorWith('Test')

    placeCaretAtEnd(editor)
    insertLineBreakAtCaret(editor)

    expect(editor.innerHTML).toBe('Test<br><br>')
    expect(composerPlainText(editor)).toBe('Test\n\n')
    expect(caretIsAt(editor, 2)).toBe(true)
  })

  it('breaks mid-text without touching the rest of the line', () => {
    const editor = editorWith('abc ceci')
    const text = editor.firstChild as Text
    const selection = window.getSelection()!

    selection.setBaseAndExtent(text, 4, text, 4)
    insertLineBreakAtCaret(editor)

    expect(editor.innerHTML).toBe('abc <br>ceci')
    expect(composerPlainText(editor)).toBe('abc \nceci')
    expect(caretIsAt(editor, 2)).toBe(true)
  })

  it('replaces the selected text, then breaks at the end', () => {
    const editor = editorWith('abc ceci')
    const text = editor.firstChild as Text
    const selection = window.getSelection()!

    selection.setBaseAndExtent(text, 4, text, 8)
    insertLineBreakAtCaret(editor)

    expect(editor.innerHTML).toBe('abc <br><br>')
    expect(composerPlainText(editor)).toBe('abc \n\n')
    expect(caretIsAt(editor, 2)).toBe(true)
  })

  it('with a lone trailing <br>, adds one break in front and parks the caret between the two', () => {
    const editor = editorWith('Test<br>')
    const text = editor.firstChild as Text
    const selection = window.getSelection()!

    selection.setBaseAndExtent(text, 4, text, 4)
    insertLineBreakAtCaret(editor)

    expect(editor.innerHTML).toBe('Test<br><br>')
    expect(composerPlainText(editor)).toBe('Test\n\n')
    expect(caretIsAt(editor, 2)).toBe(true)
  })

  it('with the caret after a lone trailing <br>, adds the break behind it', () => {
    const editor = editorWith('Test<br>')
    const selection = window.getSelection()!

    selection.setBaseAndExtent(editor, 2, editor, 2)
    insertLineBreakAtCaret(editor)

    expect(editor.innerHTML).toBe('Test<br><br>')
    expect(composerPlainText(editor)).toBe('Test\n\n')
    expect(caretIsAt(editor, 2)).toBe(true)
  })

  it('leaves a break inside the text alone when the caret sits before a trailing one', () => {
    const editor = editorWith('ab c<br>')
    const text = editor.firstChild as Text
    const selection = window.getSelection()!

    selection.setBaseAndExtent(text, 2, text, 2)
    insertLineBreakAtCaret(editor)

    expect(editor.innerHTML).toBe('ab<br> c<br>')
    expect(composerPlainText(editor)).toBe('ab\n c\n')
  })
})
