// @vitest-environment jsdom
import { describe, expect, it, vi } from 'vitest'

import { collectQuickEntryAttachments, transferHasFiles } from './quick-entry-attachments'

interface FakeItem {
  directory?: boolean
  file: File
}

// jsdom has no DataTransfer constructor; this is the slice the collector reads.
function transfer(items: FakeItem[], { withItems = true } = {}): DataTransfer {
  return {
    files: items.map(item => item.file),
    items: withItems
      ? items.map(item => ({
          getAsFile: () => item.file,
          kind: 'file',
          type: item.file.type,
          webkitGetAsEntry: () => ({ isDirectory: Boolean(item.directory) })
        }))
      : []
  } as unknown as DataTransfer
}

const file = (name: string, type = '', body = 'x') => new File([body], name, { type })

describe('collectQuickEntryAttachments', () => {
  it('keeps the OS path of a file and a folder', async () => {
    const paths = new Map<File, string>()
    const notes = file('notes.md', 'text/markdown')
    const folder = file('src', '', '')
    paths.set(notes, '/Users/me/notes.md')
    paths.set(folder, '/Users/me/src')

    const result = await collectQuickEntryAttachments(transfer([{ file: notes }, { directory: true, file: folder }]), {
      getPathForFile: entry => paths.get(entry) ?? ''
    })

    expect(result).toEqual({
      attachments: [
        { kind: 'file', label: 'notes.md', path: '/Users/me/notes.md' },
        { kind: 'folder', label: 'src', path: '/Users/me/src' }
      ],
      rejected: []
    })
  })

  it('persists image bytes into the composer image cache, even when the OS gave a path', async () => {
    const saveImageBuffer = vi.fn(async () => '/cache/composer-images/abc.png')
    const shot = file('Screenshot.png', 'image/png', 'png-bytes')

    const result = await collectQuickEntryAttachments(transfer([{ file: shot }]), {
      getPathForFile: () => '/private/var/folders/TemporaryItems/Screenshot.png',
      saveImageBuffer
    })

    expect(saveImageBuffer).toHaveBeenCalledWith(expect.any(Uint8Array), '.png', 'Screenshot.png')
    expect(result.attachments).toEqual([
      { kind: 'image', label: 'Screenshot.png', path: '/cache/composer-images/abc.png' }
    ])
  })

  it('attaches a pasted clipboard image that has no path or name', async () => {
    const result = await collectQuickEntryAttachments(transfer([{ file: file('', 'image/png', 'png-bytes') }]), {
      getPathForFile: () => '',
      saveImageBuffer: async () => '/cache/composer-images/pasted.png'
    })

    expect(result.attachments).toEqual([
      { kind: 'image', label: 'Pasted image', path: '/cache/composer-images/pasted.png' }
    ])
  })

  it('falls back to the OS path when the image cannot be cached', async () => {
    const result = await collectQuickEntryAttachments(transfer([{ file: file('photo.jpg', 'image/jpeg') }]), {
      getPathForFile: () => '/Users/me/photo.jpg',
      saveImageBuffer: async () => {
        throw new Error('disk full')
      }
    })

    expect(result.attachments).toEqual([{ kind: 'image', label: 'photo.jpg', path: '/Users/me/photo.jpg' }])
  })

  it('treats an unsupported image format as a file', async () => {
    const result = await collectQuickEntryAttachments(transfer([{ file: file('photo.heic', 'image/heic') }]), {
      getPathForFile: () => '/Users/me/photo.heic'
    })

    expect(result.attachments).toEqual([{ kind: 'file', label: 'photo.heic', path: '/Users/me/photo.heic' }])
  })

  it('names what yields no usable path instead of dropping it silently', async () => {
    const result = await collectQuickEntryAttachments(transfer([{ file: file('blob.bin') }]), {
      getPathForFile: () => ''
    })

    expect(result).toEqual({ attachments: [], rejected: ['blob.bin'] })
  })

  it('reads `files` when the transfer exposes no items', async () => {
    const result = await collectQuickEntryAttachments(transfer([{ file: file('a.txt') }], { withItems: false }), {
      getPathForFile: () => '/tmp/a.txt'
    })

    expect(result.attachments).toEqual([{ kind: 'file', label: 'a.txt', path: '/tmp/a.txt' }])
  })
})

describe('transferHasFiles', () => {
  it('distinguishes a file transfer from a text-only one', () => {
    expect(transferHasFiles(transfer([{ file: file('a.txt') }]))).toBe(true)
    expect(transferHasFiles({ files: [], items: [{ kind: 'string' }] } as unknown as DataTransfer)).toBe(false)
    expect(transferHasFiles(null)).toBe(false)
  })
})
