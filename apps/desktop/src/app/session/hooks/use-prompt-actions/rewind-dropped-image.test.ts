// Retry / Regenerate / Edit / Restore of a turn whose image was pasted or dropped from the OS (HADESK-780).
// The live bubble paints such an image through its object URL (`![name](blob:…)`); the resend
// must stage the image again, never send that Markdown to the model as prompt text.
import { afterEach, describe, expect, it, type Mock, vi } from 'vitest'

import { hermesApi } from '@/api/client'
import { type ChatMessage, textPart } from '@/lib/chat-messages'
import { sentAttachmentRefs } from '@/lib/chat-runtime'
import { readDesktopFileDataUrl, readDesktopFileDataUrlLocalFirst } from '@/lib/desktop-fs'
import { type ComposerAttachment, revokeAttachmentPreviewUrl } from '@/store/composer'
import { $connection } from '@/store/session'

import { planEdit, planReload, planRestore, runRewindSubmit } from './rewind'

vi.mock('@/api/client', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  hermesApi: vi.fn()
}))

vi.mock('@/lib/desktop-fs', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  readDesktopFileDataUrl: vi.fn(),
  readDesktopFileDataUrlLocalFirst: vi.fn()
}))

vi.mock('../use-session-actions/utils', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  resolveSessionProfile: vi.fn(async () => undefined)
}))

const BLOB = 'blob:file:///b60da556-0000-4000-8000-000000000001'

const dropped = (path: string): ComposerAttachment =>
  ({ id: 'img-1', kind: 'image', label: 'image_452606.png', path, previewUrl: BLOB }) as ComposerAttachment

const row = (id: string, role: ChatMessage['role'], text: string, extra: Partial<ChatMessage> = {}): ChatMessage => ({
  id,
  role,
  parts: [textPart(text)],
  ...extra
})

async function resend(attachmentRefs: string[]): Promise<Record<string, unknown>> {
  const plan = planReload(
    [row('u1', 'user', 'what is this?', { attachmentRefs }), row('a1', 'assistant', '', { error: 'timed out' })],
    'a1'
  )!

  const request = vi.fn(async () => ({ status: 'streaming' })) as Mock
  await runRewindSubmit(
    request as never,
    'session',
    plan.text,
    plan.truncateOrdinal,
    plan.truncateMessageId,
    false,
    undefined,
    plan.truncateRowId,
    plan.sourceText,
    undefined,
    plan.confirmDeepTruncate,
    plan.submissionId,
    plan.attachmentRefs
  )

  return request.mock.calls.find(([method]) => method === 'prompt.submit')![1] as Record<string, unknown>
}

describe('resending a turn with a dropped image', () => {
  afterEach(() => {
    revokeAttachmentPreviewUrl(BLOB)
    $connection.set(null)
    vi.clearAllMocks()
  })

  it('stages the file the bubble was sent from instead of sending its preview as text', async () => {
    $connection.set({ mode: 'remote', wsUrl: 'wss://host.example/api/ws?native_dial=browser' } as never)
    vi.mocked(readDesktopFileDataUrl).mockResolvedValue('data:image/png;base64,AAAA')
    vi.mocked(hermesApi).mockResolvedValue({ path: '/profile/images/again.png', mime_type: 'image/png' })

    // The submit records the bubble's refs, then rewrites them once the upload staged the image.
    sentAttachmentRefs([dropped('/home/u/Desktop/image_452606.png')])
    const refs = sentAttachmentRefs([dropped('/profile/images/dashboard_1_image_452606.png')], true)
    expect(refs).toEqual([`![image_452606.png](${BLOB})`])

    const params = await resend(refs)

    expect(readDesktopFileDataUrl).toHaveBeenCalledWith(
      '/profile/images/dashboard_1_image_452606.png',
      expect.objectContaining({ sessionId: 'session' })
    )
    expect(params.text).toBe('what is this?')
    expect(params.attachments).toEqual([{ mime: 'image/png', path: '/profile/images/again.png' }])
  })

  it('reads a dropped file on this machine when its upload never staged it (remote retry)', async () => {
    $connection.set({ mode: 'remote', wsUrl: 'wss://host.example/api/ws?native_dial=browser' } as never)
    vi.mocked(readDesktopFileDataUrlLocalFirst).mockResolvedValue('data:image/png;base64,AAAA')
    vi.mocked(hermesApi).mockResolvedValue({ path: '/profile/images/again.png', mime_type: 'image/png' })

    // The upload failed: only the dropped file was recorded, never a staged copy.
    const refs = sentAttachmentRefs([dropped('/Users/me/Desktop/image_452606.png')])
    const params = await resend(refs)

    expect(readDesktopFileDataUrlLocalFirst).toHaveBeenCalledWith('/Users/me/Desktop/image_452606.png')
    expect(readDesktopFileDataUrl).not.toHaveBeenCalled()
    expect(params.attachments).toEqual([{ mime: 'image/png', path: '/profile/images/again.png' }])
  })

  it('reads a staged path through the gateway even when another turn dropped a local file at that path', async () => {
    $connection.set({ mode: 'remote', wsUrl: 'wss://host.example/api/ws?native_dial=browser' } as never)
    vi.mocked(readDesktopFileDataUrl).mockResolvedValue('data:image/png;base64,AAAA')
    vi.mocked(hermesApi).mockResolvedValue({ path: '/profile/images/again.png', mime_type: 'image/png' })

    // A failed local drop elsewhere shares the path of this hydrated, gateway-side image ref.
    sentAttachmentRefs([dropped('/srv/shared/chart.png')])
    await resend(['@image:/srv/shared/chart.png'])

    expect(readDesktopFileDataUrl).toHaveBeenCalledWith('/srv/shared/chart.png', expect.anything())
    expect(readDesktopFileDataUrlLocalFirst).not.toHaveBeenCalled()
  })

  it('keeps the turn attachments on an edit and a restore, which re-run the same turn', () => {
    const refs = ['@image:/profile/images/shot.png', '@file:/tmp/brief.pdf']
    const messages = [row('u1', 'user', 'what is this?', { attachmentRefs: refs }), row('a1', 'assistant', 'a chart')]

    const edit = planEdit(messages, {
      content: [{ text: 'what is this, exactly?', type: 'text' }],
      parentId: null,
      role: 'user',
      sourceId: 'u1'
    } as never)

    expect(edit?.attachmentRefs).toEqual(refs)
    expect(planRestore(messages, 'u1').attachmentRefs).toEqual(refs)
    expect(planRestore([row('u1', 'user', 'plain'), row('a1', 'assistant', 'ok')], 'u1')).not.toHaveProperty(
      'attachmentRefs'
    )
  })

  it('restores and edits an attachment-only turn (no text) by resending its attachments', () => {
    const refs = ['@image:/profile/images/shot.png']
    const messages = [row('u1', 'user', '', { attachmentRefs: refs }), row('a1', 'assistant', 'a chart')]

    expect(planRestore(messages, 'u1')).toMatchObject({ attachmentRefs: refs, text: '' })
    expect(() => planRestore([row('u1', 'user', ''), row('a1', 'assistant', 'ok')], 'u1')).toThrow(
      'Cannot restore an empty message.'
    )

    const captioned = [row('u1', 'user', 'what is this?', { attachmentRefs: refs }), row('a1', 'assistant', 'x')]
    const cleared = { content: [{ text: '', type: 'text' }], parentId: null, role: 'user', sourceId: 'u1' } as never

    expect(planEdit(captioned, cleared)).toMatchObject({ attachmentRefs: refs, text: '' })
    expect(planEdit([row('u1', 'user', 'plain'), row('a1', 'assistant', 'ok')], cleared)).toBeNull()
  })

  it('never sends an inline preview with no known source as prompt text', async () => {
    const params = await resend([`![gone.png](${BLOB})`, 'data:image/png;base64,QUJD', '@file:/tmp/brief.pdf'])

    expect(params.text).toBe('@file:/tmp/brief.pdf\n\nwhat is this?')
    expect(String(params.text)).not.toMatch(/blob:|data:/)
  })
})
