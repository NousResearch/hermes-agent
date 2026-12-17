// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  applyComposerListEnter,
  COMPOSER_BULLET,
  composerListAtCaret,
  composerListEnterAction,
  composerListMarkerOnSpace,
  composerMarkdownText,
  parseComposerListLine
} from './composer-lists'
import { composerPlainText, placeCaretAtOffset, RICH_INPUT_SLOT } from './rich-editor'

afterEach(() => {
  document.body.replaceChildren()
})

function editorWith(text: string): HTMLElement {
  const editor = document.createElement('div')

  editor.contentEditable = 'true'
  editor.dataset.slot = RICH_INPUT_SLOT
  editor.textContent = text
  document.body.append(editor)
  editor.focus()
  placeCaretAtOffset(editor, text.length)

  return editor
}

describe('parseComposerListLine', () => {
  it.each([
    ['- one', 'bullet', '-', '-', 'one'],
    ['* one', 'bullet', '*', '*', 'one'],
    ['+ one', 'bullet', '+', '+', 'one'],
    [`${COMPOSER_BULLET} one`, 'bullet', COMPOSER_BULLET, COMPOSER_BULLET, 'one'],
    ['  - nested', 'bullet', '-', '-', 'nested'],
    ['1. one', 'ordered', '1.', '2.', 'one'],
    ['3) one', 'ordered', '3)', '4)', 'one'],
    ['9. one', 'ordered', '9.', '10.', 'one']
  ])('reads %j as a %s item', (line, kind, marker, nextMarker, content) => {
    expect(parseComposerListLine(line)).toMatchObject({ content, kind, marker, nextMarker })
  })

  it.each(['-one', '1.one', '*bold*', 'text - one', '> quote', '1234567890. far'])(
    'does not read %j as a list prefix',
    line => {
      expect(parseComposerListLine(line)).toBeNull()
    }
  )

  it('keeps the indentation on continuation and measures the prefix through the space', () => {
    expect(parseComposerListLine('   * item')).toMatchObject({ indent: '   ', prefixLength: 5 })
  })
})

describe('composerListEnterAction', () => {
  it('continues a bullet with the same marker', () => {
    expect(composerListEnterAction('* item', 6)).toEqual({ insert: '\n* ', kind: 'continue' })
  })

  it('continues an ordered item with the next number and the typed delimiter', () => {
    expect(composerListEnterAction('3) item', 7)).toEqual({ insert: '\n4) ', kind: 'continue' })
  })

  it('preserves indentation', () => {
    expect(composerListEnterAction('  - nested', 10)).toEqual({ insert: '\n  - ', kind: 'continue' })
  })

  it('splits an item where the caret is', () => {
    expect(composerListEnterAction(`${COMPOSER_BULLET} first second`, 8)).toEqual({
      insert: `\n${COMPOSER_BULLET} `,
      kind: 'continue'
    })
  })

  it('leaves an empty item instead of continuing it', () => {
    expect(composerListEnterAction(`${COMPOSER_BULLET} one\n${COMPOSER_BULLET} `, 8)).toEqual({
      kind: 'exit',
      lineStart: 6,
      remove: 2
    })
  })

  it('leaves an empty item even with the caret before its marker', () => {
    expect(composerListEnterAction(`${COMPOSER_BULLET} one\n${COMPOSER_BULLET} `, 6)).toEqual({
      kind: 'exit',
      lineStart: 6,
      remove: 2
    })
  })

  it('leaves an empty ordered item', () => {
    expect(composerListEnterAction('1. one\n2. ', 10)).toEqual({ kind: 'exit', lineStart: 7, remove: 3 })
  })

  it('does not eat Enter in ordinary prose', () => {
    expect(composerListEnterAction('hello world', 11)).toBeNull()
    expect(composerListEnterAction('/model x', 8)).toBeNull()
    expect(composerListEnterAction('!ls', 3)).toBeNull()
    expect(composerListEnterAction('@alice hi', 9)).toBeNull()
  })

  it('does not split a non-empty item from inside its marker', () => {
    expect(composerListEnterAction('- item', 1)).toEqual({ kind: 'noop' })
  })

  it('finds the item at the caret line, not an earlier one', () => {
    expect(composerListAtCaret('- one\nplain', 11)).toBeNull()
    expect(composerListAtCaret('- one\n- two', 11)?.line.marker).toBe('-')
  })

  it('does not edit a list inside a fenced code block', () => {
    expect(composerListEnterAction('```\n- item', 11)).toBeNull()
    expect(composerListEnterAction('```\n- item\n```\n- item', 21)).toEqual({
      insert: '\n- ',
      kind: 'continue'
    })
  })
})

describe('composerMarkdownText', () => {
  it('serializes a composed bullet line as the Markdown bullet', () => {
    expect(composerMarkdownText(`${COMPOSER_BULLET} one\n${COMPOSER_BULLET} two`)).toBe('- one\n- two')
  })

  it('leaves inline bullets and typed Markdown alone', () => {
    expect(composerMarkdownText('one • two')).toBe('one • two')
    expect(composerMarkdownText('- one\n* two')).toBe('- one\n* two')
  })

  it('serializes an indented bullet too', () => {
    expect(composerMarkdownText(`  ${COMPOSER_BULLET} nested`)).toBe('  - nested')
  })

  it('leaves bullets inside fenced code literal', () => {
    expect(composerMarkdownText(`\`\`\`\n${COMPOSER_BULLET} code\n\`\`\`\n${COMPOSER_BULLET} item`)).toBe(
      `\`\`\`\n${COMPOSER_BULLET} code\n\`\`\`\n- item`
    )
  })
})

describe('composerListMarkerOnSpace', () => {
  it.each(['-', '*', '+'])('opens a bullet when %j is followed by a space', marker => {
    const editor = editorWith(marker)

    expect(composerListMarkerOnSpace(editor)).toBe(true)
    expect(composerPlainText(editor)).toBe(`${COMPOSER_BULLET} `)
  })

  it('banks undo before converting a marker and not when the marker stays literal', () => {
    const editor = editorWith('-')
    const beforeEdit = vi.fn(() => {
      expect(composerPlainText(editor)).toBe('-')
    })

    expect(composerListMarkerOnSpace(editor, beforeEdit)).toBe(true)
    expect(beforeEdit).toHaveBeenCalledTimes(1)

    const literal = editorWith('a -')
    const literalBeforeEdit = vi.fn()

    expect(composerListMarkerOnSpace(literal, literalBeforeEdit)).toBe(false)
    expect(literalBeforeEdit).not.toHaveBeenCalled()
  })

  it('keeps the indentation of a nested marker', () => {
    const editor = editorWith('   -')

    expect(composerListMarkerOnSpace(editor)).toBe(true)
    expect(composerPlainText(editor)).toBe(`   ${COMPOSER_BULLET} `)
  })

  it('converts a marker on a later line', () => {
    const editor = editorWith('intro\n*')

    expect(composerListMarkerOnSpace(editor)).toBe(true)
    expect(composerPlainText(editor)).toBe(`intro\n${COMPOSER_BULLET} `)
  })

  it('leaves a marker with text after the caret literal', () => {
    const editor = editorWith('-abc')

    placeCaretAtOffset(editor, 1)
    expect(composerListMarkerOnSpace(editor)).toBe(false)
    expect(composerPlainText(editor)).toBe('-abc')
  })

  it('leaves a marker with text before it literal', () => {
    const editor = editorWith('a -')

    expect(composerListMarkerOnSpace(editor)).toBe(false)
    expect(composerPlainText(editor)).toBe('a -')
  })

  it('leaves a typed ordered marker literal', () => {
    const editor = editorWith('1.')

    expect(composerListMarkerOnSpace(editor)).toBe(false)
    expect(composerPlainText(editor)).toBe('1.')
  })

  it('leaves a marker typed inside a fenced code block literal', () => {
    const editor = editorWith('```\n-')

    expect(composerListMarkerOnSpace(editor)).toBe(false)
    expect(composerPlainText(editor)).toBe('```\n-')
  })
})

describe('applyComposerListEnter', () => {
  it('opens the next bullet on Enter at the end of an item', () => {
    const editor = editorWith(`${COMPOSER_BULLET} one`)

    expect(applyComposerListEnter(editor, false)).toBe(true)
    expect(composerPlainText(editor)).toBe(`${COMPOSER_BULLET} one\n${COMPOSER_BULLET} `)
  })

  it('continues an ordered list with the next number', () => {
    const editor = editorWith('9. nine')

    expect(applyComposerListEnter(editor, false)).toBe(true)
    expect(composerPlainText(editor)).toBe('9. nine\n10. ')
  })

  it('leaves an empty item and keeps the list above it', () => {
    const editor = editorWith(`${COMPOSER_BULLET} one\n${COMPOSER_BULLET} `)

    expect(applyComposerListEnter(editor, false)).toBe(true)
    expect(composerPlainText(editor)).toBe(`${COMPOSER_BULLET} one\n`)
  })

  it('splits an item at the caret, moving the tail to the new item', () => {
    const editor = editorWith(`${COMPOSER_BULLET} first second`)

    placeCaretAtOffset(editor, 8)
    expect(applyComposerListEnter(editor, false)).toBe(true)
    expect(composerPlainText(editor)).toBe(`${COMPOSER_BULLET} first \n${COMPOSER_BULLET} second`)
  })

  it('does nothing in ordinary prose, leaving Enter to send', () => {
    const editor = editorWith('hello world')

    expect(applyComposerListEnter(editor, false)).toBe(false)
    expect(composerPlainText(editor)).toBe('hello world')
  })

  it('leaves an empty item even when the caret sits at its start', () => {
    const editor = editorWith(`${COMPOSER_BULLET} one\n${COMPOSER_BULLET} `)

    placeCaretAtOffset(editor, 6)
    expect(applyComposerListEnter(editor, false)).toBe(true)
    expect(composerPlainText(editor)).toBe(`${COMPOSER_BULLET} one\n`)
  })

  it('ignores a held (repeated) Enter instead of continuing or leaving', () => {
    const editor = editorWith(`${COMPOSER_BULLET} one\n${COMPOSER_BULLET} `)

    expect(applyComposerListEnter(editor, true)).toBe(true)
    expect(composerPlainText(editor)).toBe(`${COMPOSER_BULLET} one\n${COMPOSER_BULLET} `)
  })
})
