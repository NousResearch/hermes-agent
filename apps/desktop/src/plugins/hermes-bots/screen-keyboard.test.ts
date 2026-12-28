// @vitest-environment jsdom
/**
 * The phone keyboard bridge: what the hidden textarea's edits replay as key presses on the remote screen.
 */

import { describe, expect, it } from 'vitest'

import { bindPhoneKeyboard, charKeysym, KEYBOARD_FILLER, keyboardEdit, needsShift, XK } from './screen-keyboard'

describe('keyboardEdit', () => {
  it('types what was appended', () => {
    expect(keyboardEdit('__', '__Ab')).toEqual({ backspaces: 0, text: 'Ab' })
  })

  it('deletes what was removed', () => {
    expect(keyboardEdit('__ab', '__a')).toEqual({ backspaces: 1, text: '' })
  })

  it('replays an autocorrection as backspaces, then the corrected text', () => {
    expect(keyboardEdit('__teh', '__the ')).toEqual({ backspaces: 2, text: 'he ' })
  })

  it('counts characters, never half a surrogate pair', () => {
    expect(keyboardEdit('_😀', '_😁')).toEqual({ backspaces: 1, text: '😁' })
    expect(keyboardEdit('_😀😀', '_')).toEqual({ backspaces: 2, text: '' })
  })
})

describe('charKeysym', () => {
  it.each([
    ['a', 0x61],
    ['A', 0x41],
    ['@', 0x40],
    [' ', 0x20],
    ['é', 0xe9],
    ['\n', XK.Return],
    ['\t', XK.Tab]
  ])('%j types keysym %i', (ch, keysym) => {
    expect(charKeysym(ch)).toBe(keysym)
  })

  it('gives a Unicode keysym beyond Latin-1', () => {
    expect(charKeysym('ş')).toBe(0x0100015f)
    expect(charKeysym('😀')).toBe(0x0101f600)
  })

  it('skips control characters', () => {
    expect(charKeysym('\u0007')).toBeNull()
    expect(charKeysym('\u0085')).toBeNull()
  })
})

describe('needsShift', () => {
  it.each([
    ['A', true],
    ['É', true],
    ['Ş', true],
    ['a', false],
    ['ş', false],
    ['@', false],
    ['1', false],
    ['ß', false]
  ])('%j: %s', (ch, shifted) => {
    expect(needsShift(ch)).toBe(shifted)
  })
})

describe('bindPhoneKeyboard', () => {
  type Sent = [number, null | string] | [number, null | string, boolean]

  function setup() {
    const input = document.createElement('textarea')
    document.body.append(input)
    const sent: Sent[] = []
    const off = bindPhoneKeyboard(input, (keysym, code, down) =>
      sent.push(down === undefined ? [keysym, code] : [keysym, code, down])
    )

    return { input, off, sent }
  }

  function type(input: HTMLTextAreaElement, value: string) {
    input.value = value
    input.dispatchEvent(new Event('input'))
  }

  it('replays typed text and backspaces, holding Shift for an uppercase letter', () => {
    const { input, sent } = setup()
    input.focus()
    type(input, `${KEYBOARD_FILLER}Hi`)
    type(input, `${KEYBOARD_FILLER}H`)

    expect(sent).toEqual([
      [XK.Shift_L, 'ShiftLeft', true],
      [0x48, null],
      [XK.Shift_L, 'ShiftLeft', false],
      [0x69, null],
      [XK.BackSpace, 'Backspace']
    ])
  })

  it('types a shifted symbol and a non-Latin-1 capital as themselves', () => {
    const { input, sent } = setup()
    type(input, `${KEYBOARD_FILLER}@Ş`)

    expect(sent).toEqual([
      [0x40, null],
      [XK.Shift_L, 'ShiftLeft', true],
      [0x0100015e, null],
      [XK.Shift_L, 'ShiftLeft', false]
    ])
  })

  it('sends Enter and the arrow keys from keydown without touching the text', () => {
    const { input, sent } = setup()
    const enter = new KeyboardEvent('keydown', { cancelable: true, code: 'Enter', key: 'Enter' })
    input.dispatchEvent(enter)
    input.dispatchEvent(new KeyboardEvent('keydown', { cancelable: true, code: 'ArrowLeft', key: 'ArrowLeft' }))

    expect(enter.defaultPrevented).toBe(true)
    expect(sent).toEqual([
      [XK.Return, 'Enter'],
      [XK.Left, 'ArrowLeft']
    ])
    expect(input.value).toBe(KEYBOARD_FILLER)
  })

  it('leaves keydown alone while the keyboard is composing, and for keys that edit the text', () => {
    const { input, sent } = setup()
    const composing = new KeyboardEvent('keydown', { cancelable: true, isComposing: true, key: 'Enter' })
    const letter = new KeyboardEvent('keydown', { cancelable: true, key: 'a' })
    input.dispatchEvent(composing)
    input.dispatchEvent(letter)

    expect(sent).toEqual([])
    expect(composing.defaultPrevented).toBe(false)
    expect(letter.defaultPrevented).toBe(false)
  })

  it('refills once the filler is used up, and stops after unbind', () => {
    const { input, off, sent } = setup()
    type(input, '')

    expect(sent).toHaveLength(KEYBOARD_FILLER.length)
    expect(input.value).toBe(KEYBOARD_FILLER)

    off()
    type(input, `${KEYBOARD_FILLER}x`)
    expect(sent).toHaveLength(KEYBOARD_FILLER.length)
  })

  it('refills when the text grows long', () => {
    const { input, sent } = setup()
    type(input, `${KEYBOARD_FILLER}${'a'.repeat(KEYBOARD_FILLER.length + 1)}`)

    expect(sent).toHaveLength(KEYBOARD_FILLER.length + 1)
    expect(input.value).toBe(KEYBOARD_FILLER)
    type(input, `${KEYBOARD_FILLER}b`)
    expect(sent.at(-1)).toEqual([0x62, null])
  })
})
