import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import type { ComponentProps } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { expectDownloaded, observeDownloads } from './canonical-download-test-utils'

const request = vi.hoisted(() => vi.fn())
vi.mock('@hermes/plugin-sdk', async () => {
  const { captureGroupRequests } = await import('./canonical-group-contract-test-utils')

  return {
    ...await (await import('./group-test-utils')).pluginSdkMock({}),
    randomUuid: (await import('@hermes/shared')).randomUuid,
    host: { requestProfile: captureGroupRequests(request).request },
    Button: (props: ComponentProps<'button'>) => <button {...props} />
  }
})
vi.mock('./canonical-group-labels', () => ({
  useCanonicalGroupLabels: () => ({ attachFiles: 'Attach files', download: 'Download',
    removeAttachment: 'Remove', uploadFailed: 'Attachment failed',
    playAttachment: 'Play', close: 'Close', mediaPreviewFailed: 'Cannot play this attachment' })
}))

import { CanonicalGroupAttachments } from './canonical-group-attachments'

const binding = { connectionId: 'remote-owner', profile: 'reviewer', roomId: 'room' }
const originalDesktop = window.hermesDesktop
afterEach(() => { cleanup(); request.mockReset(); vi.restoreAllMocks(); vi.unstubAllGlobals(); window.hermesDesktop = originalDesktop })

it.each([32, 1_048_576])('uploads all %i bytes using the canonical owner method', async size => {
  const bytes = Uint8Array.from({ length: size }, (_, index) => index % 256)
  const file = new File([bytes], 'report.bin', { type: 'application/octet-stream' })
  // jsdom lacks Blob.arrayBuffer; preserve its real FileReader implementation.
  Object.defineProperty(file, 'arrayBuffer', { value: async () => bytes.buffer })
  const uploaded = { attachment_id: 'file-one', kind: 'file', name: file.name, mime: file.type, size }
  request.mockImplementation(async (route, method, params) => {
    expect(route).toMatchObject({ connectionId: binding.connectionId, targetProfile: binding.profile })

    if (method !== 'groups.attachment.upload') {throw new Error('Unknown gateway method')}
    expect(params).toMatchObject({ profile: binding.profile, room_id: binding.roomId, name: file.name })
    const decoded = Uint8Array.from(atob(params.data_base64), value => value.charCodeAt(0))
    expect(Buffer.from(decoded).equals(Buffer.from(bytes))).toBe(true)

    return { ...uploaded, sha256: 'receipt-digest', state: 'uploaded', created_at: 123,
      idempotent: false, room_id: binding.roomId, authority: { gateway_id: 'owner', epoch: 1 } }
  })
  const changed = vi.fn()
  const submit = vi.fn(event => event.preventDefault())
  const view = render(<form onSubmit={submit}><CanonicalGroupAttachments attachments={[]} binding={binding} disabled={false} onChange={changed} /></form>)
  fireEvent.click(screen.getByRole('button', { name: 'Attach files' }))
  fireEvent.change(view.container.querySelector('input')!, { target: { files: [file] } })
  await waitFor(() => expect(changed).toHaveBeenCalledWith([uploaded]), { timeout: 2000 })
  expect(request).toHaveBeenCalledTimes(1)
  expect(submit).not.toHaveBeenCalled()
})

it('downloads only the selected committed attachment from its captured owner', async () => {
  const attachment = { attachment_id: 'file-one', event_id: 'event-one', kind: 'file', name: 'report.bin', mime: 'application/octet-stream' }
  const save = vi.fn().mockResolvedValue(undefined)
  const observed = observeDownloads()
  window.hermesDesktop = { saveImageBuffer: save } as unknown as typeof window.hermesDesktop
  request.mockImplementation(async (route, method, params) => {
    expect(route).toMatchObject({ connectionId: binding.connectionId, targetProfile: binding.profile })

    if (method !== 'groups.attachment.download') {throw new Error('Unknown gateway method')}
    expect(params).toEqual({ profile: binding.profile, room_id: binding.roomId,
      event_id: attachment.event_id, attachment_id: attachment.attachment_id })

    return { ...attachment, data_base64: 'AAEC/w==' }
  })
  const submit = vi.fn(event => event.preventDefault())
  const changed = vi.fn()
  render(<form onSubmit={submit}><CanonicalGroupAttachments attachments={[attachment]} binding={binding} disabled={false} onChange={changed} /></form>)
  fireEvent.click(screen.getByRole('button', { name: 'Download' }))
  await waitFor(() => expect(observed.downloads).toHaveLength(1))
  await expectDownloaded(observed, new Uint8Array([0, 1, 2, 255]), attachment.name, attachment.mime)
  expect(save).not.toHaveBeenCalled()
  expect(request).toHaveBeenCalledTimes(1)
  await waitFor(() => expect((screen.getByRole('button', { name: 'Remove' }) as HTMLButtonElement).disabled).toBe(false))
  fireEvent.click(screen.getByRole('button', { name: 'Remove' }))
  expect(changed).toHaveBeenCalledWith([])
  expect(submit).not.toHaveBeenCalled()
})

it('lets the room attach several files from one picker without dropping the first', async () => {
  const first = new File([new Uint8Array([1, 2, 3])], 'photo.png', { type: 'image/png' })
  const second = new File([new Uint8Array([4, 5, 6])], 'report.pdf', { type: 'application/pdf' })
  const uploaded = [
    { attachment_id: 'photo-one', kind: 'image', name: first.name, mime: first.type, size: 3 },
    { attachment_id: 'report-two', kind: 'pdf', name: second.name, mime: second.type, size: 3 }
  ]

  request.mockImplementation(async (_route, method, params) => {
    if (method !== 'groups.attachment.upload') {throw new Error('Unknown gateway method')}

    const match = uploaded.find(item => item.name === params.name)!

    return { ...match }
  })

  const changed = vi.fn()
  const submit = vi.fn(event => event.preventDefault())
  const view = render(<form onSubmit={submit}><CanonicalGroupAttachments attachments={[]} binding={binding} disabled={false} onChange={changed} /></form>)
  const input = view.container.querySelector<HTMLInputElement>('input[type="file"]')!

  expect(input.multiple).toBe(true)

  fireEvent.change(input, { target: { files: [first, second] } })

  await waitFor(() => expect(changed).toHaveBeenLastCalledWith(uploaded), { timeout: 2000 })
  expect(request).toHaveBeenCalledTimes(2)
  expect(changed).toHaveBeenCalledWith([uploaded[0]])
  expect(submit).not.toHaveBeenCalled()
})

it.each([['audio/mpeg', 'AUDIO'], ['audio/wav', 'AUDIO'], ['video/mp4', 'VIDEO'], ['video/webm', 'VIDEO']])('plays a committed %s only after clicking its Play button', async (mime, tag) => {
  const attachment = { attachment_id: 'file-one', event_id: 'event-one', kind: 'file', name: 'sample', mime }
  const makeUrl = vi.fn(() => 'blob:https://hermes.example/media')
  const revokeUrl = vi.fn()
  vi.stubGlobal('URL', { createObjectURL: makeUrl, revokeObjectURL: revokeUrl })
  request.mockResolvedValue({ ...attachment, data_base64: 'AAEC/w==' })
  const view = render(<CanonicalGroupAttachments attachments={[attachment]} binding={binding} disabled={false} readOnly />)
  expect(view.container.querySelector('audio,video')).toBeNull()
  expect(request).not.toHaveBeenCalled()
  fireEvent.click(screen.getByRole('button', { name: 'Play: sample' }))
  await waitFor(() => expect(view.container.querySelector('audio,video')?.tagName).toBe(tag))
  expect(request.mock.calls[0][1]).toBe('groups.attachment.download')
  expect(request.mock.calls[0][2]).toMatchObject({ room_id: 'room', event_id: 'event-one', attachment_id: 'file-one' })
  expect(makeUrl.mock.calls).toHaveLength(1)
  const player = view.container.querySelector('audio,video')!
  expect(player.hasAttribute('controls')).toBe(true)
  expect(player.hasAttribute('autoplay')).toBe(false)
  expect(screen.getByRole('button', { name: 'Download' })).toBeTruthy()
  view.unmount()
  expect(revokeUrl).toHaveBeenCalledWith('blob:https://hermes.example/media')
})

it('surfaces a rejected fetch without mounting a player or disabling Download', async () => {
  const a = { attachment_id: 'file-one', event_id: 'event-one', kind: 'file', name: 'sample', mime: 'audio/mpeg' }
  const makeUrl = vi.fn(() => 'blob:https://hermes.example/media')
  vi.stubGlobal('URL', { createObjectURL: makeUrl, revokeObjectURL: vi.fn() })
  request.mockRejectedValue(new Error('Request rejected'))
  const view = render(<CanonicalGroupAttachments attachments={[a]} binding={binding} disabled={false} readOnly />)
  fireEvent.click(screen.getByRole('button', { name: 'Play: sample' }))
  await waitFor(() => expect(screen.getByRole('alert').textContent).toContain('Cannot play this attachment'))
  expect(makeUrl).not.toHaveBeenCalled()
  expect(view.container.querySelector('audio,video')).toBeNull()
  expect(screen.getByRole('button', { name: 'Download' }).hasAttribute('disabled')).toBe(false)
  expect(screen.getByRole('button', { name: 'Play: sample' }).getAttribute('aria-busy')).toBe('false')
})

it('dismisses an active preview when disabled and revokes its Blob URL', async () => {
  const a = { attachment_id: 'file-one', event_id: 'event-one', kind: 'file', name: 'sample', mime: 'video/webm' }
  const revokeUrl = vi.fn()
  vi.stubGlobal('URL', { createObjectURL: () => 'blob:https://hermes.example/media', revokeObjectURL: revokeUrl })
  request.mockResolvedValue({ ...a, data_base64: 'AAEC/w==' })
  const view = render(<CanonicalGroupAttachments attachments={[a]} binding={binding} disabled={false} readOnly />)
  fireEvent.click(screen.getByRole('button', { name: 'Play: sample' }))
  await waitFor(() => expect(view.container.querySelector('video')).toBeTruthy())
  view.rerender(<CanonicalGroupAttachments attachments={[a]} binding={binding} disabled readOnly />)
  expect(view.container.querySelector('audio,video')).toBeNull()
  expect(revokeUrl).toHaveBeenCalledWith('blob:https://hermes.example/media')
  expect(screen.getByRole('button', { name: 'Play: sample' }).hasAttribute('disabled')).toBe(true)
  expect(screen.getByRole('button', { name: 'Download' }).hasAttribute('disabled')).toBe(true)
  expect(request).toHaveBeenCalledTimes(1)
})

it('keeps Download available when the decoder rejects the attachment', async () => {
  const a = { attachment_id: 'file-one', event_id: 'event-one', kind: 'file', name: 'sample', mime: 'video/mp4' }
  const revokeUrl = vi.fn()
  vi.stubGlobal('URL', { createObjectURL: () => 'blob:https://hermes.example/media', revokeObjectURL: revokeUrl })
  request.mockResolvedValue({ ...a, data_base64: 'AAEC/w==' })
  const view = render(<CanonicalGroupAttachments attachments={[a]} binding={binding} disabled={false} readOnly />)
  fireEvent.click(screen.getByRole('button', { name: 'Play: sample' }))
  await waitFor(() => expect(view.container.querySelector('video')).toBeTruthy())
  fireEvent.error(view.container.querySelector('video')!)
  expect(screen.getByRole('alert').textContent).toContain('Cannot play this attachment')
  expect(view.container.querySelector('video')).toBeNull()
  expect(screen.getByRole('button', { name: 'Download' }).hasAttribute('disabled')).toBe(false)
  expect(revokeUrl).toHaveBeenCalledOnce()
})

it('does not expose a preview for HTML or an uncommitted upload', () => {
  const a = { attachment_id: 'file-one', kind: 'file', name: 'sample', mime: 'audio/mpeg' }
  const b = { ...a, attachment_id: 'file-two', name: 'markup', event_id: 'event-two', mime: 'text/html' }
  const view = render(<CanonicalGroupAttachments attachments={[a, b]} binding={binding} disabled={false} readOnly />)
  expect(screen.queryByRole('button', { name: /^Play/ })).toBeNull()
  expect(view.container.querySelector('audio,video')).toBeNull()
  expect(request).not.toHaveBeenCalled()
})

it('discards an attachment fetch that finishes after its room is left', async () => {
  const a = { attachment_id: 'file-one', event_id: 'event-one', kind: 'file', name: 'sample', mime: 'audio/mpeg' }
  const createObjectURL = vi.fn(() => 'blob:https://hermes.example/media')
  vi.stubGlobal('URL', { createObjectURL, revokeObjectURL: vi.fn() })
  let finish!: (value: unknown) => void
  request.mockReturnValue(new Promise(resolve => { finish = resolve }))
  const view = render(<CanonicalGroupAttachments attachments={[a]} binding={binding} disabled={false} readOnly />)
  fireEvent.click(screen.getByRole('button', { name: 'Play: sample' }))
  view.rerender(<CanonicalGroupAttachments attachments={[]} binding={{ ...binding, roomId: 'other' }} disabled={false} readOnly />)
  await act(async () => { finish({ ...a, data_base64: 'AAEC/w==' }) })
  expect(createObjectURL).not.toHaveBeenCalled()
  expect(view.container.querySelector('audio')).toBeNull()
})

it('never shows the previous room response in a newly switched room even while its own media load is pending', async () => {
  const a = { attachment_id: 'file-a', event_id: 'event-a', kind: 'file', name: 'sample-a', mime: 'audio/mpeg' }
  const b = { attachment_id: 'file-b', event_id: 'event-b', kind: 'file', name: 'sample-b', mime: 'audio/mpeg' }
  const createObjectURL = vi.fn(() => 'blob:https://hermes.example/media')
  vi.stubGlobal('URL', { createObjectURL, revokeObjectURL: vi.fn() })
  let finishA!: (value: unknown) => void
  let finishB!: (value: unknown) => void
  request.mockImplementation((_route: unknown, method: string, params: Record<string, string>) => {
    expect(method).toBe('groups.attachment.download')
    return new Promise(resolve => {
      if (params.attachment_id === 'file-a') { finishA = resolve }
      else if (params.attachment_id === 'file-b') { finishB = resolve }
      else { throw new Error(`Unexpected attachment ${params.attachment_id}`) }
    })
  })
  const view = render(<CanonicalGroupAttachments attachments={[a]} binding={binding} disabled={false} readOnly />)
  fireEvent.click(screen.getByRole('button', { name: 'Play: sample-a' }))
  expect(request.mock.calls[0][2]).toMatchObject({ room_id: 'room', event_id: 'event-a', attachment_id: 'file-a' })
  const other = { ...binding, roomId: 'room-two' }
  view.rerender(<CanonicalGroupAttachments attachments={[b]} binding={other} disabled={false} readOnly />)
  fireEvent.click(screen.getByRole('button', { name: 'Play: sample-b' }))
  expect(request.mock.calls[1][2]).toMatchObject({ room_id: 'room-two', event_id: 'event-b', attachment_id: 'file-b' })
  await act(async () => { finishA({ ...a, data_base64: 'AAEC/w==' }) })
  expect(createObjectURL).not.toHaveBeenCalled()
  expect(view.container.querySelector('audio,video')).toBeNull()
  expect(view.container.textContent).not.toContain('sample-a')
  await act(async () => { finishB({ ...b, data_base64: 'AAEC/w==' }) })
  await waitFor(() => expect(view.container.querySelector('audio')).toBeTruthy())
  expect(view.container.querySelector('audio')?.getAttribute('aria-label')).toBe('sample-b')
  expect(createObjectURL).toHaveBeenCalledTimes(1)
})
