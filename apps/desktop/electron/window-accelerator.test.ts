import assert from 'node:assert/strict'

import { test } from 'vitest'

import { FOCUS_GRACE_MS, windowAcceleratorAction, type WindowAcceleratorInput } from './window-accelerator'

function chord(overrides: Partial<WindowAcceleratorInput> = {}): WindowAcceleratorInput {
  return {
    alt: false,
    control: false,
    key: '',
    meta: false,
    shift: false,
    type: 'keyDown',
    ...overrides
  }
}

test('claims Close Tab on a Windows Ctrl+W keyDown', () => {
  assert.equal(windowAcceleratorAction(chord({ key: 'w', control: true }), false), 'close-tab')
})

test('ignores a Windows Ctrl+W keyUp left over from another app', () => {
  assert.equal(windowAcceleratorAction(chord({ type: 'keyUp', key: 'w', control: true }), false), 'ignore')
})

test('claims Close Tab on a macOS Cmd+W keyDown', () => {
  assert.equal(windowAcceleratorAction(chord({ key: 'w', meta: true }), true), 'close-tab')
})

test('claims Reload on a Windows Ctrl+R keyDown', () => {
  assert.equal(windowAcceleratorAction(chord({ key: 'r', control: true }), false), 'reload')
})

test('claims Close Tab and Reload on a layout whose letters are not Latin', () => {
  // Russian: the W and R keys type 'ц' and 'к'.
  const closeTab = chord({ code: 'KeyW', key: 'ц', control: true })

  assert.equal(windowAcceleratorAction(closeTab, false), 'close-tab')
  assert.equal(windowAcceleratorAction({ ...closeTab, isAutoRepeat: true }, false), 'swallow')
  assert.equal(windowAcceleratorAction(closeTab, false, FOCUS_GRACE_MS - 1), 'swallow')
  assert.equal(windowAcceleratorAction(chord({ code: 'KeyR', key: 'к', control: true }), false), 'reload')
})

test('keeps Close Tab on the typed character of a Latin layout', () => {
  // AZERTY's KeyW types 'z'; Dvorak types 'w' on the comma key.
  assert.equal(windowAcceleratorAction(chord({ code: 'KeyW', key: 'z', control: true }), false), 'ignore')
  assert.equal(windowAcceleratorAction(chord({ code: 'Comma', key: 'w', control: true }), false), 'close-tab')
})

test('claims zoom reset on Ctrl+0 keyDown', () => {
  assert.equal(windowAcceleratorAction(chord({ key: '0', control: true }), false), 'zoom-reset')
})

test('claims zoom in on Ctrl+= keyDown', () => {
  assert.equal(windowAcceleratorAction(chord({ key: '=', control: true }), false), 'zoom-in')
})

test('claims zoom in when Plus arrives as Shift+=', () => {
  assert.equal(windowAcceleratorAction(chord({ key: '=', control: true, shift: true }), false), 'zoom-in')
  assert.equal(windowAcceleratorAction(chord({ key: '+', control: true, shift: true }), false), 'zoom-in')
})

test('claims zoom out on Ctrl+- keyDown', () => {
  assert.equal(windowAcceleratorAction(chord({ key: '-', control: true }), false), 'zoom-out')
})

test('does not treat Ctrl+Shift+W as Close Tab', () => {
  assert.equal(windowAcceleratorAction(chord({ key: 'w', control: true, shift: true }), false), 'ignore')
})

test('does not treat Ctrl+Shift+R as Reload', () => {
  assert.equal(windowAcceleratorAction(chord({ key: 'r', control: true, shift: true }), false), 'ignore')
})

test('does not treat Ctrl+Shift+0 as zoom reset', () => {
  assert.equal(windowAcceleratorAction(chord({ key: '0', control: true, shift: true }), false), 'ignore')
})

test('does not treat Ctrl+Shift+- as zoom out', () => {
  assert.equal(windowAcceleratorAction(chord({ key: '-', control: true, shift: true }), false), 'ignore')
})

test('does not claim a chord that uses the other platform modifier', () => {
  assert.equal(windowAcceleratorAction(chord({ key: 'w', meta: true }), false), 'ignore')
  assert.equal(windowAcceleratorAction(chord({ key: 'w', control: true }), true), 'ignore')
})

test('does not claim an Alt-modified chord', () => {
  assert.equal(windowAcceleratorAction(chord({ key: 'w', control: true, alt: true }), false), 'ignore')
  assert.equal(windowAcceleratorAction(chord({ key: '0', control: true, alt: true }), false), 'ignore')
})

test('folds letter case for Close Tab and Reload only', () => {
  assert.equal(windowAcceleratorAction(chord({ key: 'W', control: true }), false), 'close-tab')
  assert.equal(windowAcceleratorAction(chord({ key: 'R', meta: true }), true), 'reload')
})

test('swallows an auto-repeating Ctrl+W or Ctrl+R instead of acting on it (#105498)', () => {
  assert.equal(windowAcceleratorAction(chord({ key: 'w', control: true, isAutoRepeat: true }), false), 'swallow')
  assert.equal(windowAcceleratorAction(chord({ key: 'w', meta: true, isAutoRepeat: true }), true), 'swallow')
  assert.equal(windowAcceleratorAction(chord({ key: 'r', control: true, isAutoRepeat: true }), false), 'swallow')
})

test('swallows Ctrl+W and Ctrl+R that land inside the post-focus grace window (#105498)', () => {
  assert.equal(windowAcceleratorAction(chord({ key: 'w', control: true }), false, 0), 'swallow')
  assert.equal(windowAcceleratorAction(chord({ key: 'r', control: true }), false, FOCUS_GRACE_MS - 1), 'swallow')
})

test('acts on Ctrl+W and Ctrl+R once the post-focus grace window has passed', () => {
  assert.equal(windowAcceleratorAction(chord({ key: 'w', control: true }), false, FOCUS_GRACE_MS), 'close-tab')
  assert.equal(windowAcceleratorAction(chord({ key: 'r', meta: true }), true, FOCUS_GRACE_MS + 50), 'reload')
})

test('keeps zoom on auto-repeat and inside the focus grace window (holding Ctrl+= zooms)', () => {
  assert.equal(windowAcceleratorAction(chord({ key: '=', control: true, isAutoRepeat: true }), false), 'zoom-in')
  assert.equal(windowAcceleratorAction(chord({ key: '-', control: true }), false, 0), 'zoom-out')
})

test('toggles fullscreen on a plain F11 keyDown on Windows and Linux', () => {
  assert.equal(windowAcceleratorAction(chord({ key: 'F11' }), false), 'toggle-fullscreen')
  // No modifier and no focus grace: F11 must answer immediately even as the
  // window gains focus (unlike the destructive Close Tab chord).
  assert.equal(windowAcceleratorAction(chord({ key: 'F11' }), false, 0), 'toggle-fullscreen')
})

test('swallows an auto-repeating F11 instead of toggling repeatedly', () => {
  assert.equal(windowAcceleratorAction(chord({ key: 'F11', isAutoRepeat: true }), false), 'swallow')
})

test('leaves a renderer-claimed F11, and its auto-repeats, untouched', () => {
  // The renderer owns F11 when a saved binding, keybind recording, or the
  // focused integrated terminal claims it, so nothing may swallow the key.
  assert.equal(windowAcceleratorAction(chord({ key: 'F11' }), false, 0, true), 'ignore')
  assert.equal(windowAcceleratorAction(chord({ key: 'F11', isAutoRepeat: true }), false, 0, true), 'ignore')
})

test('still claims Ctrl+W and Ctrl+R while F11 belongs to the renderer', () => {
  assert.equal(windowAcceleratorAction(chord({ key: 'w', control: true }), false, 0, true), 'swallow')
  assert.equal(windowAcceleratorAction(chord({ key: 'w', control: true }), false, FOCUS_GRACE_MS, true), 'close-tab')
  assert.equal(
    windowAcceleratorAction(chord({ key: 'r', control: true, isAutoRepeat: true }), false, 0, true),
    'swallow'
  )
  assert.equal(windowAcceleratorAction(chord({ key: 'r', control: true }), false, FOCUS_GRACE_MS + 1, true), 'reload')
})

test('ignores F11 keyUp', () => {
  assert.equal(windowAcceleratorAction(chord({ key: 'F11', type: 'keyUp' }), false), 'ignore')
})

test('ignores modified F11 chords so they stay with the page', () => {
  assert.equal(windowAcceleratorAction(chord({ key: 'F11', control: true }), false), 'ignore')
  assert.equal(windowAcceleratorAction(chord({ key: 'F11', alt: true }), false), 'ignore')
  assert.equal(windowAcceleratorAction(chord({ key: 'F11', shift: true }), false), 'ignore')
  assert.equal(windowAcceleratorAction(chord({ key: 'F11', meta: true }), false), 'ignore')
})

test('ignores F11 on macOS so Ctrl+Cmd+F remains the only fullscreen chord', () => {
  assert.equal(windowAcceleratorAction(chord({ key: 'F11' }), true), 'ignore')
  assert.equal(windowAcceleratorAction(chord({ key: 'F11', control: true }), true), 'ignore')
  assert.equal(windowAcceleratorAction(chord({ key: 'f', control: true, meta: true }), true), 'ignore')
})
