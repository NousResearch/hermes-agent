import { parseXlsx } from './xlsx-preview'
import type { XlsxWorkbook } from './xlsx-preview-model'

export type XlsxWorkerResult = { ok: true; workbook: XlsxWorkbook } | { ok: false; error: string }

const scope = self as unknown as {
  onmessage: (event: MessageEvent<unknown>) => Promise<void>
  postMessage: (result: XlsxWorkerResult) => void
}

scope.onmessage = async ({ data }) => {
  try {
    if (!(data instanceof ArrayBuffer)) {
      throw new Error('Invalid XLSX: expected an ArrayBuffer')
    }

    const workbook = await parseXlsx(data)
    scope.postMessage({ ok: true, workbook })
  } catch (error) {
    scope.postMessage({ ok: false, error: error instanceof Error ? error.message : 'Unable to parse XLSX workbook' })
  }
}
