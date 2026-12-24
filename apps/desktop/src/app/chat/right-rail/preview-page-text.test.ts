// @vitest-environment jsdom
import { afterEach, describe, expect, it } from 'vitest'

import { PREVIEW_PAGE_TEXT_SCRIPT } from './preview-page-text'

const read = () => new Function('return ' + PREVIEW_PAGE_TEXT_SCRIPT)() as string

// jsdom has no layout, hence no innerText.
const setInnerText = (element: Element, value: string) =>
  Object.defineProperty(element, 'innerText', { configurable: true, value })

afterEach(() => {
  document.body.replaceChildren()
  delete (document.body as { innerText?: string }).innerText
})

describe('preview page text', () => {
  it('includes the text of a same-origin frame', () => {
    const frame = document.body.appendChild(document.createElement('iframe'))
    setInnerText(document.body, 'parent heading')
    setInnerText(frame.contentDocument!.body, 'checkbox label inside the frame')

    const text = read()

    expect(text).toContain('parent heading')
    expect(text).toContain('checkbox label inside the frame')
  })

  it('says so when a frame cannot be entered', () => {
    const frame = document.body.appendChild(document.createElement('iframe'))
    Object.defineProperty(frame, 'contentDocument', { value: null })
    setInnerText(document.body, 'parent heading')

    expect(read()).toContain('[Frame not readable from this page:')
  })
})
