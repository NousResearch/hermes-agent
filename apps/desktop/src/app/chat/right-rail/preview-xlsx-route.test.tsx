import { cleanup, render, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import type * as DesktopFs from '@/lib/desktop-fs'

import { LocalFilePreview } from './preview-file'

const { readBytes, readText } = vi.hoisted(() => ({
  readBytes: vi.fn(async () => 'data:application/octet-stream;base64,UEsDBA=='),
  readText: vi.fn()
}))

vi.mock('@/lib/desktop-fs', async importOriginal => ({
  ...(await importOriginal<typeof DesktopFs>()),
  readDesktopFileDataUrl: readBytes,
  readDesktopFileText: readText
}))

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  vi.clearAllMocks()
})

it('routes binary XLSX documents to the workbook viewer rather than the text refusal', async () => {
  const postMessage = vi.fn()
  vi.stubGlobal(
    'Worker',
    class {
      postMessage = postMessage
      terminate = vi.fn()
      onmessage = null
      onerror = null
    }
  )
  const path = '/work/График.xlsx'

  const view = render(
    <LocalFilePreview
      reloadKey={0}
      sessionId="owner"
      target={{
        kind: 'file',
        source: path,
        path,
        label: 'График.xlsx',
        url: `file://${path}`,
        previewKind: 'xlsx',
        binary: true,
        large: true
      }}
    />
  )

  await waitFor(() => expect(postMessage).toHaveBeenCalled())
  expect(readBytes).toHaveBeenCalledWith(path, { sessionId: 'owner' })
  expect(readText).not.toHaveBeenCalled()
  expect(view.queryByText('Preview anyway')).toBeNull()
})
