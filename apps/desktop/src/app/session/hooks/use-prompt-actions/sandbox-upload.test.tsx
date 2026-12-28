import { cleanup } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { type ComposerAttachment, $composerAttachments } from '@/store/composer'
import { $connection, $currentCwd } from '@/store/session'

import { actRender, Harness, type HarnessHandle, RUNTIME_SESSION_ID } from './index-test-utils'

vi.mock('@/hermes', () => ({
  getLatestSessionMessages: vi.fn(async () => ({ messages: [], session_id: 'session' })),
  getProfiles: vi.fn(async () => ({ profiles: [] })),
  getSession: vi.fn(),
  PROMPT_SUBMIT_REQUEST_TIMEOUT_MS: 1_800_000,
  setApiRequestProfile: vi.fn(),
  transcribeAudio: vi.fn()
}))

describe('macOS sandbox container attachment upload', () => {
  afterEach(() => {
    cleanup()
    $composerAttachments.set([])
    $connection.set(null)
    $currentCwd.set('')
    vi.restoreAllMocks()
  })

  it('uploads bytes and omits path for macOS sandboxed container files in local mode', async () => {
    $connection.set({ mode: 'local' } as never)
    $currentCwd.set('/Users/mac/Desktop/Hermes')
    const readFileDataUrlForAttach = vi.fn(async () => 'data:application/octet-stream;base64,aGVsbG8=')
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true, writable: true,
      value: { readFileDataUrlForAttach }
    })

    const wechatPath = '/Users/mac/Library/Containers/com.tencent.xinWeChat/Data/temp/drag/quote.docx'
    const attachment: ComposerAttachment = {
      id: 'file:quote.docx',
      kind: 'file',
      label: 'quote.docx',
      path: wechatPath,
      refText: `@file:\`${wechatPath}\``
    }

    const calls: { method: string; params?: Record<string, unknown> }[] = []

    const requestGateway = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      calls.push({ method, params })

      if (method === 'file.attach') {
        return { attached: true, ref_text: '@file:/Users/mac/.hermes/attachments/quote.docx', uploaded: true } as never
      }

      return {} as never
    })

    let handle: HarnessHandle | null = null
    await actRender(
      <Harness onReady={h => (handle = h)} refreshSessions={async () => undefined} requestGateway={requestGateway} />
    )

    const ok = await handle!.submitText('read quote', { attachments: [attachment] })

    expect(ok).toBe(true)
    expect(readFileDataUrlForAttach).toHaveBeenCalledWith(wechatPath)
    expect(calls[0]).toEqual({
      method: 'file.attach',
      params: {
        name: 'quote.docx',
        session_id: RUNTIME_SESSION_ID,
        data_url: 'data:application/octet-stream;base64,aGVsbG8='
      }
    })
    expect(calls[0]?.params).not.toHaveProperty('path')
    expect(calls[1]).toEqual({
      method: 'prompt.submit',
      params: {
        submission_id: expect.any(String),
        session_id: RUNTIME_SESSION_ID,
        text: '@file:/Users/mac/.hermes/attachments/quote.docx\n\nread quote'
      }
    })
  })
})
