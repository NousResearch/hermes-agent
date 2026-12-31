// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { actEngineSource, actInPage } from './act-in-page'

function page(html: string) {
  document.body.innerHTML = html
}

/** jsdom lays nothing out, so `resolve` would treat every box as hidden. */
function layOut() {
  vi.spyOn(Element.prototype, 'getBoundingClientRect').mockImplementation(
    () => ({ bottom: 40, height: 40, left: 0, right: 40, top: 0, width: 40, x: 0, y: 0 }) as DOMRect
  )
}

describe('upload', () => {
  const payload = (text: string) => ({
    b64: Buffer.from(text).toString('base64'),
    name: 'resume.pdf',
    type: 'application/pdf'
  })

  // jsdom has no DataTransfer; the guest page is Chromium, where this is native.
  beforeEach(() => {
    vi.restoreAllMocks()
    layOut()
    vi.stubGlobal(
      'DataTransfer',
      class {
        files: File[] = []
        items = { add: (file: File) => this.files.push(file) }
      }
    )
  })
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('attaches the file to the last input in a matched row and fires input + change', () => {
    page('<div class="ashby-application-form-input-file"><input type="file" id="autofill"><input type="file" id="resume"></div>')
    const events: string[] = []
    const resume = document.getElementById('resume') as HTMLInputElement
    const autofill = document.getElementById('autofill') as HTMLInputElement
    resume.addEventListener('input', () => events.push('input'))
    resume.addEventListener('change', () => events.push('change'))

    const result = actInPage(document, {}, {
      kind: 'upload',
      selector: '.ashby-application-form-input-file',
      file: payload('PDF bytes')
    })

    expect(result.success).toBe(true)
    expect(result.acted).toContain('resume.pdf')
    expect(resume.files).toHaveLength(1)
    expect(resume.files![0].name).toBe('resume.pdf')
    expect(resume.files![0].type).toBe('application/pdf')
    expect(resume.files![0].size).toBe(9)
    expect(events).toEqual(['input', 'change'])
    expect(autofill.files).toHaveLength(0)
  })

  it('bare, takes the first input[type=file] on the page', () => {
    page('<input type="file" id="first"><input type="file" id="second">')

    const result = actInPage(document, {}, { kind: 'upload', file: payload('x') })

    expect(result.success).toBe(true)
    expect((document.getElementById('first') as HTMLInputElement).files).toHaveLength(1)
    expect((document.getElementById('second') as HTMLInputElement).files).toHaveLength(0)
  })

  it('runs in the injected engine', () => {
    page('<input type="file" id="resume">')
    const injected = new Function('return ' + actEngineSource())() as typeof actInPage

    const result = injected(document, {}, { kind: 'upload', selector: '#resume', file: payload('x') })

    expect(result.success).toBe(true)
    expect((document.getElementById('resume') as HTMLInputElement).files).toHaveLength(1)
  })

  it('names a missing payload, bad base64 and a page with no file input', () => {
    page('<div id="zone">drop here</div>')

    expect(actInPage(document, {}, { kind: 'upload', selector: '#zone' }).error).toContain('payload')
    expect(
      actInPage(document, {}, { kind: 'upload', selector: '#zone', file: { b64: '%%%', name: 'a', type: 'text/plain' } }).error
    ).toContain('base64')
    expect(actInPage(document, {}, { kind: 'upload', file: payload('x') }).error).toContain('No input[type=file]')
  })
})
