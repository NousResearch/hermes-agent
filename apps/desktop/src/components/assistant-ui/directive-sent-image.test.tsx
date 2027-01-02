// @vitest-environment jsdom
import { act, cleanup, render } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { sentAttachmentRefs } from '@/lib/chat-runtime'
import type * as ImageResize from '@/lib/image-resize'
import { FALLBACK_PLACEHOLDER } from '@/lib/image-resize'
import type * as Media from '@/lib/media'
import { type ComposerAttachment, revokeAttachmentPreviewUrl } from '@/store/composer'

import { DirectiveContent } from './directive-content'

const LOCAL = 'data:image/png;base64,TE9DQUw='
const REMOTE = 'data:image/png;base64,UkVNT1RF'
const download = vi.hoisted(() => vi.fn<(path: string) => Promise<string>>())

vi.mock('@/lib/media', async original => ({
  ...(await original<typeof Media>()),
  gatewayMediaDataUrl: download,
  isRemoteGateway: () => true
}))
vi.mock('@/lib/image-resize', async original => ({
  ...(await original<typeof ImageResize>()),
  downscaleDataUrlForPreview: async (url: string) => url
}))

afterEach(() => {
  cleanup()
  Reflect.deleteProperty(window, 'hermesDesktop')
})

const picked: ComposerAttachment = {
  id: 'image:shot',
  kind: 'image',
  label: 'shot.png',
  path: '/Users/me/shot.png',
  thumbnailUrl: LOCAL
}

const shownImage = (container: HTMLElement) => container.querySelector('img')?.getAttribute('src')

it('keeps the local preview of a sent image until the remote copy has downloaded', async () => {
  window.hermesDesktop = { readFileDataUrl: vi.fn() } as never
  const remote = Promise.withResolvers<string>()
  // The gateway has no file at this machine's path; its own copy arrives later.
  download.mockImplementation(path => (path === '/srv/up/1.png' ? remote.promise : Promise.reject(new Error('404'))))

  const view = render(<DirectiveContent text={sentAttachmentRefs([picked])[0]} />)
  await act(async () => {})
  expect(shownImage(view.container)).toBe(LOCAL)

  view.rerender(<DirectiveContent text={sentAttachmentRefs([{ ...picked, path: '/srv/up/1.png' }], true)[0]} />)
  await act(async () => {})
  expect(shownImage(view.container)).toBe(LOCAL)

  await act(async () => remote.resolve(REMOTE))
  expect(shownImage(view.container)).toBe(REMOTE)
})

it('keeps the preview when the stored turn names the gateway\'s own copy, and only for that upload', async () => {
  window.hermesDesktop = { readFileDataUrl: vi.fn() } as never
  download.mockImplementation(() => new Promise(() => {}))
  const stored = (name: string) => `@image:/srv/cache/documents/native-inputs/${'a1'.repeat(32)}/${name}`

  sentAttachmentRefs([{ ...picked, mime: 'image/png', path: '/srv/images/dashboard_1_ab12_shot.png' }], true)

  expect(shownImage(render(<DirectiveContent text={stored('dashboard_1_ab12_shot.png')} />).container)).toBe(LOCAL)
  expect(shownImage(render(<DirectiveContent text={stored('shot.png')} />).container)).toBeUndefined()
})

it('never paints the blank thumbnail of an image that could not be resized', async () => {
  window.hermesDesktop = { readFileDataUrl: vi.fn() } as never
  download.mockImplementation(() => new Promise(() => {}))
  sentAttachmentRefs([{ ...picked, path: '/srv/up/3.svg', thumbnailUrl: FALLBACK_PLACEHOLDER }], true)

  expect(shownImage(render(<DirectiveContent text="@image:/srv/up/3.svg" />).container)).toBeUndefined()
})

it('shows the placeholder again once a dropped image\'s preview URL is revoked', async () => {
  window.hermesDesktop = { readFileDataUrl: vi.fn() } as never
  download.mockImplementation(() => new Promise(() => {}))
  const blob = 'blob:http://desktop/1'
  sentAttachmentRefs([{ ...picked, path: '/srv/up/2.png', previewUrl: blob, thumbnailUrl: undefined }], true)

  const first = render(<DirectiveContent text="@image:/srv/up/2.png" />)
  expect(shownImage(first.container)).toBe(blob)
  first.unmount()

  revokeAttachmentPreviewUrl(blob)
  expect(shownImage(render(<DirectiveContent text="@image:/srv/up/2.png" />).container)).toBeUndefined()
})
