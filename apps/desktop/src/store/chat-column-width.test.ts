// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from 'vitest'

import {
  $chatColumnWidth,
  CHAT_COLUMN_WIDTH_DEFAULT,
  CHAT_COLUMN_WIDTH_MAX,
  CHAT_COLUMN_WIDTH_MIN,
  CHAT_COLUMN_WIDTH_PRESETS,
  chatColumnWidthCss,
  clampChatColumnWidth,
  paintChatColumnWidth,
  resetChatColumnWidth,
  setChatColumnWidth
} from './chat-column-width'

describe('clampChatColumnWidth', () => {
  it('treats zero and nonsense as "no cap"', () => {
    expect(clampChatColumnWidth(0)).toBe(0)
    expect(clampChatColumnWidth(-40)).toBe(0)
    expect(clampChatColumnWidth(Number.NaN)).toBe(0)
  })

  it('holds a real width inside the readable range', () => {
    expect(clampChatColumnWidth(CHAT_COLUMN_WIDTH_MIN - 200)).toBe(CHAT_COLUMN_WIDTH_MIN)
    expect(clampChatColumnWidth(CHAT_COLUMN_WIDTH_MAX + 200)).toBe(CHAT_COLUMN_WIDTH_MAX)
    expect(clampChatColumnWidth(901.4)).toBe(901)
  })
})

describe('chatColumnWidthCss', () => {
  it('maps the full-width sentinel to 100%', () => {
    expect(chatColumnWidthCss(0)).toBe('100%')
    expect(chatColumnWidthCss(900)).toBe('900px')
  })
})

describe('$chatColumnWidth', () => {
  beforeEach(() => {
    window.localStorage.clear()
    resetChatColumnWidth()
  })

  it('paints the documented CSS variable the transcript and composer both read', () => {
    setChatColumnWidth(820)

    expect($chatColumnWidth.get()).toBe(820)
    expect(document.documentElement.style.getPropertyValue('--chat-column-max-width')).toBe('820px')

    paintChatColumnWidth(0)
    expect(document.documentElement.style.getPropertyValue('--chat-column-max-width')).toBe('100%')
  })

  it('remembers the choice across a reload, including an explicit full width', () => {
    setChatColumnWidth(700)
    expect(window.localStorage.getItem('hermes.desktop.chat-column-width.v2')).toBe('700')

    setChatColumnWidth(0)
    expect(window.localStorage.getItem('hermes.desktop.chat-column-width.v2')).toBe('0')
  })

  it('leaves an untouched default out of storage, so the default can move later', () => {
    resetChatColumnWidth()

    expect($chatColumnWidth.get()).toBe(CHAT_COLUMN_WIDTH_DEFAULT)
    expect(window.localStorage.getItem('hermes.desktop.chat-column-width.v2')).toBeNull()
  })

  it('offers presets that all survive the clamp', () => {
    for (const preset of CHAT_COLUMN_WIDTH_PRESETS) {
      expect(clampChatColumnWidth(preset.width)).toBe(preset.width)
    }

    expect(CHAT_COLUMN_WIDTH_PRESETS.some(preset => preset.width === CHAT_COLUMN_WIDTH_DEFAULT)).toBe(true)
  })
})
