// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

import { attachUpload } from './preview-upload'

const grant = {
  url: 'https://example.org/job',
  name: 'sample.pdf',
  mime: 'application/pdf',
  selector: '#cv',
  data: 'JVBERi0xLjQ='
}
afterEach(() => {
  document.body.replaceChildren()
  vi.unstubAllGlobals()
})

it('does not send file bytes to a different document', async () => {
  const run = vi.fn(async () => 'https://example.org/other')
  expect((await attachUpload(grant, run, () => true)).success).toBe(false)
  expect(run.mock.calls).toEqual([['window.location.href']])
})

it('refuses after the tab changes during preflight', async () => {
  const run = vi.fn(async () => grant.url)
  expect((await attachUpload(grant, run, () => !run.mock.calls.length)).success).toBe(false)
  expect(run).toHaveBeenCalledTimes(1)
})

// jsdom lacks DataTransfer and a constructible FileList. Exercise the actual
// serialized guest function with a minimal file list and real DOM events.
function guest(href = grant.url) {
  return async (source: string) => Function('window', `return ${source}`)({ location: { href, protocol: 'https:' } })
}

it('selects one file, fires events in order and refuses replacement', async () => {
  const input = document.createElement('input')
  input.id = 'cv'
  input.type = 'file'
  document.body.append(input)
  Object.defineProperty(input, 'files', { writable: true, value: null })
  vi.stubGlobal(
    'DataTransfer',
    class {
      files: File[] & { item?: (i: number) => File } = []
      items = {
        add: (f: File) => {
          this.files.push(f)
          this.files.item = i => this.files[i]!
        }
      }
    }
  )
  const events: string[] = []
  for (const kind of ['input', 'change']) {
    input.addEventListener(kind, () => events.push(kind))
  }
  expect(await attachUpload(grant, guest(), () => true)).toMatchObject({ success: true })
  expect(input.files?.[0]).toMatchObject({ name: 'sample.pdf', size: 8, type: 'application/pdf' })
  expect((await attachUpload(grant, guest(), () => true)).success).toBe(false)
  expect(events).toEqual(['input', 'change'])
})

it.each([
  '',
  '<input id="cv">',
  '<input id="cv" type="file" disabled>',
  '<input id="cv" type="file"><input id="cv" type="file">'
])('refuses an unsuitable target: %s', async html => {
  document.body.innerHTML = html
  expect((await attachUpload(grant, guest(), () => true)).success).toBe(false)
})
