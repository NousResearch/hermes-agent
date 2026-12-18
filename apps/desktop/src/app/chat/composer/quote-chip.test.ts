// @vitest-environment jsdom
import { describe, expect, it } from 'vitest'

import { encodeQuote, expandQuoteRefs, QUOTE_LABEL_MAX } from '@/lib/reply-quote'

import { insertInlineRefsIntoEditor } from './inline-refs'
import { composerPlainText, renderComposerContents, RICH_INPUT_SLOT } from './rich-editor'

const makeEditor = () => {
  const editor = document.createElement('div')

  editor.dataset.slot = RICH_INPUT_SLOT
  editor.contentEditable = 'true'
  document.body.append(editor)

  return editor
}

const quote = (text: string) => ({ kind: 'quote', value: `\`${encodeQuote(text)}\`` })
const tok = (text: string) => `@quote:\`${encodeQuote(text)}\``

describe('select-to-reply quote chip', () => {
  it('inserts a quote block with its caption, text and remove control', () => {
    const editor = makeEditor()

    insertInlineRefsIntoEditor(editor, [quote('Jackson still has the softer opponent')])

    const chip = editor.querySelector<HTMLElement>('[data-ref-kind="quote"]')

    expect(chip).not.toBeNull()
    expect(chip?.contentEditable).toBe('false')
    expect(chip?.querySelector('[data-quote-caption]')?.textContent).toBeTruthy()
    expect(chip?.querySelector('[data-quote-text]')?.textContent).toBe('Jackson still has the softer opponent')
    expect(chip?.querySelector('[data-quote-remove]')).not.toBeNull()
  })

  it('serialises to a @quote token that carries the FULL text, trailing punctuation included', () => {
    const editor = makeEditor()

    insertInlineRefsIntoEditor(editor, [quote('is it done?')])

    expect(composerPlainText(editor)).toBe(`${tok('is it done?')} `)
  })

  it('cuts the displayed text off with an ellipsis but keeps the whole quote in the token', () => {
    const editor = makeEditor()
    const long = 'word '.repeat(80).trim()

    insertInlineRefsIntoEditor(editor, [quote(long)])

    const shown = editor.querySelector('[data-quote-text]')?.textContent ?? ''

    expect(shown.length).toBeLessThanOrEqual(QUOTE_LABEL_MAX)
    expect(shown.endsWith('…')).toBe(true)
    expect(expandQuoteRefs(composerPlainText(editor))).toBe(`> ${long}`)
  })

  it('stacks a second quote below, even when the caret sits mid-sentence', () => {
    const editor = makeEditor()

    insertInlineRefsIntoEditor(editor, [quote('first')])
    editor.append(document.createTextNode('my take on that'))
    // Caret parked at the very start, as if the user clicked back into the line.
    const range = document.createRange()

    range.setStart(editor, 0)
    range.collapse(true)
    window.getSelection()?.removeAllRanges()
    window.getSelection()?.addRange(range)

    insertInlineRefsIntoEditor(editor, [quote('second')])

    const text = composerPlainText(editor)

    expect(text.indexOf(tok('first'))).toBeLessThan(text.indexOf('my take on that'))
    expect(text.indexOf('my take on that')).toBeLessThan(text.indexOf(tok('second')))
    expect(editor.querySelectorAll('[data-ref-kind="quote"]')).toHaveLength(2)
  })

  it('leaves no stray blank line between two quotes that have nothing typed between them', () => {
    const editor = makeEditor()

    insertInlineRefsIntoEditor(editor, [quote('a')])
    insertInlineRefsIntoEditor(editor, [quote('b')])

    const between = Array.from(editor.childNodes).filter(
      node => node.nodeType === Node.TEXT_NODE && !(node.textContent || '').trim()
    )

    // Only the trailing typing space remains.
    expect(between).toHaveLength(1)
    expect(editor.lastChild).toBe(between[0])
  })

  it('hydrates from draft text (restore / undo) back into the same block', () => {
    const editor = makeEditor()

    const draft = `${tok('one')} first\n${tok('two')} second`

    renderComposerContents(editor, draft)

    expect(editor.querySelectorAll('[data-ref-kind="quote"]')).toHaveLength(2)
    expect(composerPlainText(editor)).toBe(draft)
  })

  it('round-trips a multi-line quote', () => {
    const editor = makeEditor()
    const multi = 'line one\n    line two'

    insertInlineRefsIntoEditor(editor, [quote(multi)])

    expect(editor.querySelector('[data-quote-text]')?.textContent).toBe('line one line two')
    expect(expandQuoteRefs(composerPlainText(editor))).toBe('> line one\n>     line two')
  })

  it('sends quote → comment → quote → comment in order', () => {
    const editor = makeEditor()

    insertInlineRefsIntoEditor(editor, [quote('Jackson has the softer opponent')])
    editor.append(document.createTextNode('why softer?'))
    insertInlineRefsIntoEditor(editor, [quote('avoid the outright winner market')])
    editor.append(document.createTextNode('and what would change your mind?'))

    expect(expandQuoteRefs(composerPlainText(editor))).toBe(
      '> Jackson has the softer opponent\n\nwhy softer?\n\n> avoid the outright winner market\n\nand what would change your mind?'
    )
  })

  it('does not turn typed @quote: text into a chip, on typing or on draft restore', () => {
    const editor = makeEditor()
    const typed = 'see the @quote:`docs` page and @quote:docs too'

    renderComposerContents(editor, typed)

    expect(editor.querySelectorAll('[data-ref-kind="quote"]')).toHaveLength(0)
    expect(composerPlainText(editor)).toBe(typed)
    expect(expandQuoteRefs(typed)).toBe(typed)
  })

  it('hides the × from assistive tech (mouse-only; Backspace/Delete removes the chip)', () => {
    const editor = makeEditor()

    insertInlineRefsIntoEditor(editor, [quote('x')])

    const remove = editor.querySelector('[data-quote-remove]')

    expect(remove?.getAttribute('role')).toBeNull()
    expect(remove?.getAttribute('aria-hidden')).toBe('true')
  })
})
