// @vitest-environment jsdom
import { afterEach, beforeEach, expect, test, vi } from 'vitest'

import type { ComposerAttachment } from '@/store/composer'

import type { SubmissionDestination } from './submission-destination'
import { uploadServerOwnedImage } from './upload-server-image'

const STORED = { mime_type: 'image/png', path: '/gateway/images/a.png' }
const JPEG = 'data:image/jpeg;base64,/9j/'

const destination = {
  connectionMode: 'remote',
  owner: { connectionId: 'c1', mode: 'remote', profile: 'work', targetProfile: 'work' },
  source: {}
} as unknown as SubmissionDestination

const attachment = { id: 'a', kind: 'image', label: 'a.png', path: '/local/a.png' } as ComposerAttachment
const previous = window.hermesDesktop

const api = vi.fn()
const readFileDataUrl = vi.fn()
const readFileDataUrlForAttach = vi.fn()
const uploadLocalFile = vi.fn()

beforeEach(() => {
  api.mockResolvedValue(STORED)
  readFileDataUrl.mockResolvedValue(JPEG)
  readFileDataUrlForAttach.mockResolvedValue(JPEG)
  uploadLocalFile.mockResolvedValue(STORED)
  window.hermesDesktop = { ...previous, api, readFileDataUrl, readFileDataUrlForAttach, uploadLocalFile } as never
})

afterEach(() => {
  window.hermesDesktop = previous
  vi.resetAllMocks()
})

const send = (over: Partial<ComposerAttachment> = {}, clip = false) =>
  uploadServerOwnedImage({ ...attachment, ...over }, destination, '/local/a.png', 'a.png', 's1', clip)

test.each([
  [false, '/api/chat/image-upload'],
  [true, '/api/chat/media-upload']
])('a file on this machine is named to main, its bytes never read here (clip: %s)', async (clip, path) => {
  expect(await send({}, clip)).toMatchObject({ attachedSessionId: 's1', mime: STORED.mime_type, path: STORED.path })
  expect(uploadLocalFile).toHaveBeenCalledExactlyOnceWith({
    connectionId: 'c1', filename: 'a.png', filePath: '/local/a.png', passive: undefined, path, profile: 'work'
  })

  for (const unused of [api, readFileDataUrl, readFileDataUrlForAttach]) {
    expect(unused).not.toHaveBeenCalled()
  }
})

test.each(['avif', 'heic', 'heif'])('sends a cached untyped %s preview as an image', async ext => {
  const name = `photo.${ext}`
  const previewUrl = 'data:application/octet-stream;base64,AAAAHGZ0eXA='
  await uploadServerOwnedImage({ ...attachment, previewUrl }, destination, '/local/' + name, name, 's1')
  expect(api).toHaveBeenCalledWith(expect.objectContaining({
    body: { data_url: `data:image/${ext};base64,AAAAHGZ0eXA=`, filename: name },
    path: '/api/chat/image-upload'
  }))
})

test('an image already in hand is sent as its bytes', async () => {
  await send({ previewUrl: JPEG })
  expect(uploadLocalFile).not.toHaveBeenCalled()
  expect(readFileDataUrl).not.toHaveBeenCalled()
  expect(api).toHaveBeenCalledWith(expect.objectContaining({ body: { data_url: JPEG, filename: 'a.png' }, path: '/api/chat/image-upload' }))
})

test.each([
  ['a shell without the bridge method', () => { window.hermesDesktop = { ...window.hermesDesktop, uploadLocalFile: undefined } as never }],
  ['a main process from before the update', () => uploadLocalFile.mockRejectedValue(
    new Error("Error invoking remote method 'hermes:uploadLocalFile': Error: No handler registered for 'hermes:uploadLocalFile'")
  )]
])('%s gets the data URL path', async (_name, arrange) => {
  arrange()
  await send()
  await send({}, true)
  expect(readFileDataUrl).toHaveBeenCalledExactlyOnceWith('/local/a.png')
  expect(readFileDataUrlForAttach).toHaveBeenCalledExactlyOnceWith('/local/a.png')
  expect(api.mock.calls.map(([request]) => [request.path, request.body])).toEqual([
    ['/api/chat/image-upload', { data_url: JPEG, filename: 'a.png' }],
    ['/api/chat/media-upload', { data_url: JPEG, filename: 'a.png' }]
  ])
})

test('a refused upload is reported, not sent again', async () => {
  uploadLocalFile.mockRejectedValue(new Error('413: {"detail":"Image is too large; cap is 25 MB"}'))
  await expect(send()).rejects.toThrow('413')
  expect(api).not.toHaveBeenCalled()
})
