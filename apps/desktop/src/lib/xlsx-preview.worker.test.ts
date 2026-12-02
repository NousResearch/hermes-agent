import ExcelJS from 'exceljs'
// @vitest-environment node
import { afterEach, expect, it, vi } from 'vitest'

afterEach(() => vi.unstubAllGlobals())

it('worker posts a parsed workbook and a serializable failure without executing content', async () => {
  const postMessage = vi.fn()
  const scope = globalThis as unknown as { onmessage: (event: MessageEvent) => Promise<void> }
  vi.stubGlobal('self', globalThis)
  vi.stubGlobal('onmessage', undefined)
  vi.stubGlobal('postMessage', postMessage)
  vi.stubGlobal('importScripts', () => {})
  await import('./xlsx-preview.worker')
  const book = new ExcelJS.Workbook()
  book.addWorksheet('Worker').getCell('A1').value = '<script>alert(1)</script>'
  const bytes = Uint8Array.from(new Uint8Array(await book.xlsx.writeBuffer())).buffer
  await scope.onmessage({ data: bytes } as MessageEvent)
  expect(postMessage.mock.calls[0][0]).toMatchObject({
    ok: true,
    workbook: { sheets: [{ name: 'Worker', cells: [{ text: '<script>alert(1)</script>' }] }] }
  })
  await scope.onmessage({ data: new ArrayBuffer(4) } as MessageEvent)
  expect(postMessage.mock.calls[1][0]).toEqual({ ok: false, error: 'Invalid XLSX: not a ZIP workbook' })
  await scope.onmessage({ data: 'not bytes' } as MessageEvent)
  expect(postMessage.mock.calls[2][0]).toEqual({ ok: false, error: 'Invalid XLSX: expected an ArrayBuffer' })
})
