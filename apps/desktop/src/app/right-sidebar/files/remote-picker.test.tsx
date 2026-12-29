import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { DesktopFsRemotePicker } from '@/lib/desktop-fs'

import { RemoteFolderPicker } from './remote-picker'

// A tiny backend filesystem: the picker reads it through readDesktopDir and
// grows it through createRemoteDir, the same two calls it makes for real.
const dirs = vi.hoisted(() => new Set<string>())
// A Windows gateway's folders, set by the test that needs them: `/` lists its drives.
const windowsDirs = vi.hoisted((): Record<string, string[]> => ({}))
const picker = vi.hoisted(() => ({ current: null as DesktopFsRemotePicker | null }))

const createRemoteDir = vi.hoisted(() =>
  vi.fn(async (path: string) => {
    dirs.add(path)

    return path
  })
)

vi.mock('@/lib/desktop-fs', () => ({
  createRemoteDir,
  readDesktopDir: async (path: string) => {
    if (windowsDirs[path]) {
      return { entries: windowsDirs[path].map(dir => ({ isDirectory: true, name: dir, path: dir })) }
    }

    const prefix = path === '/' ? '/' : `${path}/`

    const entries = [...dirs]
      .filter(dir => dir.startsWith(prefix) && !dir.slice(prefix.length).includes('/') && dir !== path)
      .map(dir => ({ isDirectory: true, name: dir.slice(prefix.length), path: dir }))

    return { entries }
  },
  setDesktopFsRemotePicker: (next: DesktopFsRemotePicker | null) => {
    picker.current = next
  }
}))

function openPicker(defaultPath: string) {
  let result: Promise<string[]> = Promise.resolve([])

  act(() => {
    result = picker.current!.selectPaths({ defaultPath, directories: true })
  })

  return result
}

beforeEach(() => {
  dirs.clear()
  Object.keys(windowsDirs).forEach(path => delete windowsDirs[path])
  dirs.add('/home')
  dirs.add('/home/me')
  dirs.add('/home/me/existing')
  createRemoteDir.mockClear()
})

afterEach(cleanup)

describe('RemoteFolderPicker', () => {
  it('creates a folder on the backend under the current path and selects it', async () => {
    render(<RemoteFolderPicker />)
    const selection = openPicker('/home/me')

    await screen.findByText('existing')

    fireEvent.click(screen.getByRole('button', { name: 'New folder' }))
    const input = screen.getByRole('textbox', { name: 'Folder name' })
    fireEvent.change(input, { target: { value: 'fresh-project' } })
    fireEvent.keyDown(input, { key: 'Enter' })

    await waitFor(() => expect(createRemoteDir).toHaveBeenCalledWith('/home/me/fresh-project'))

    // The picker lands inside the new folder, so Select picks it.
    await waitFor(() => expect(screen.queryByRole('textbox', { name: 'Folder name' })).toBeNull())
    fireEvent.click(screen.getByRole('button', { name: 'Select folder' }))

    await expect(selection).resolves.toEqual(['/home/me/fresh-project'])
  })

  it('drops a New folder reply that lands after its pick closed, leaving the next pick where it is', async () => {
    let finish!: (path: string) => void
    createRemoteDir.mockImplementationOnce(
      (path: string) =>
        new Promise<string>(resolve => {
          finish = () => {
            dirs.add(path)
            resolve(path)
          }
        })
    )
    render(<RemoteFolderPicker />)
    void openPicker('/home/me')
    await screen.findByText('existing')

    fireEvent.click(screen.getByRole('button', { name: 'New folder' }))
    const input = screen.getByRole('textbox', { name: 'Folder name' })
    fireEvent.change(input, { target: { value: 'late' } })
    fireEvent.keyDown(input, { key: 'Enter' })
    await waitFor(() => expect(createRemoteDir).toHaveBeenCalled())
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))

    // The next pick (another machine's, say) starts elsewhere; the old reply must not move it.
    const next = openPicker('/home')
    await screen.findByText('me')
    await act(async () => finish('/home/me/late'))
    fireEvent.click(screen.getByRole('button', { name: 'Select folder' }))

    await expect(next).resolves.toEqual(['/home'])
  })

  it("a newer pick settles the one it replaces and drops that pick's in-flight New folder", async () => {
    let finish!: (path: string) => void
    createRemoteDir.mockImplementationOnce(
      (path: string) =>
        new Promise<string>(resolve => {
          finish = () => {
            dirs.add(path)
            resolve(path)
          }
        })
    )
    render(<RemoteFolderPicker />)
    const older = openPicker('/home/me')
    await screen.findByText('existing')

    fireEvent.click(screen.getByRole('button', { name: 'New folder' }))
    const input = screen.getByRole('textbox', { name: 'Folder name' })
    fireEvent.change(input, { target: { value: 'late' } })
    fireEvent.keyDown(input, { key: 'Enter' })
    await waitFor(() => expect(createRemoteDir).toHaveBeenCalled())

    // Another machine's pick opens over it without a Cancel in between.
    const newer = openPicker('/home')
    await expect(older).resolves.toEqual([])
    await screen.findByText('me')
    await act(async () => finish('/home/me/late'))

    // The newer pick is idle (New folder usable) and still where it started.
    expect((screen.getByRole('button', { name: 'New folder' }) as HTMLButtonElement).disabled).toBe(false)
    fireEvent.click(screen.getByRole('button', { name: 'Select folder' }))

    await expect(newer).resolves.toEqual(['/home'])
  })

  it('rejects names that would escape the current folder without calling the backend', async () => {
    render(<RemoteFolderPicker />)
    void openPicker('/home/me')

    await screen.findByText('existing')

    fireEvent.click(screen.getByRole('button', { name: 'New folder' }))
    const input = screen.getByRole('textbox', { name: 'Folder name' })

    for (const name of ['..', 'a/b']) {
      fireEvent.change(input, { target: { value: name } })
      fireEvent.keyDown(input, { key: 'Enter' })
    }

    expect(createRemoteDir).not.toHaveBeenCalled()
    expect(screen.getByRole('textbox', { name: 'Folder name' })).toBeTruthy()
  })

  it('Escape abandons the new folder name without closing the picker', async () => {
    render(<RemoteFolderPicker />)
    void openPicker('/home/me')

    await screen.findByText('existing')

    fireEvent.click(screen.getByRole('button', { name: 'New folder' }))
    fireEvent.keyDown(screen.getByRole('textbox', { name: 'Folder name' }), { key: 'Escape' })

    expect(screen.queryByRole('textbox', { name: 'Folder name' })).toBeNull()
    expect(screen.getByRole('button', { name: 'Select folder' })).toBeTruthy()
    expect(createRemoteDir).not.toHaveBeenCalled()
  })

  it('moves from one Windows drive to another through the list of drives', async () => {
    Object.assign(windowsDirs, {
      '/': ['C:\\', 'Z:\\'],
      'C:\\': ['C:\\Users'],
      'C:\\Users': ['C:\\Users\\me'],
      'C:\\Users\\me': ['C:\\Users\\me\\src'],
      'Z:\\': ['Z:\\work']
    })
    render(<RemoteFolderPicker />)
    const selection = openPicker('C:\\Users\\me')
    const button = (name: string) => screen.getByRole('button', { name }) as HTMLButtonElement

    await screen.findByText('src')
    fireEvent.click(button('Users'))
    await screen.findByText('me')
    fireEvent.click(button('..'))
    await screen.findByText('Users')
    fireEvent.click(button('..'))
    await screen.findByText('Z:/')
    // The list of drives is not a folder.
    expect([button('Select folder').disabled, button('New folder').disabled]).toEqual([true, true])

    fireEvent.click(button('Z:/'))
    await screen.findByText('work')
    fireEvent.click(button('New folder'))
    const input = screen.getByRole('textbox', { name: 'Folder name' })
    fireEvent.change(input, { target: { value: 'fresh' } })
    fireEvent.keyDown(input, { key: 'Enter' })
    await waitFor(() => expect(createRemoteDir).toHaveBeenCalledWith('Z:\\fresh'))
    await waitFor(() => expect(screen.queryByRole('textbox', { name: 'Folder name' })).toBeNull())
    fireEvent.click(button('Select folder'))

    await expect(selection).resolves.toEqual(['Z:\\fresh'])
  })

  it('surfaces a backend failure inline and keeps the picker where it was', async () => {
    createRemoteDir.mockRejectedValueOnce(new Error('Directory is not writable'))
    render(<RemoteFolderPicker />)
    const selection = openPicker('/home/me')

    await screen.findByText('existing')

    fireEvent.click(screen.getByRole('button', { name: 'New folder' }))
    const input = screen.getByRole('textbox', { name: 'Folder name' })
    fireEvent.change(input, { target: { value: 'locked' } })
    fireEvent.keyDown(input, { key: 'Enter' })

    await screen.findByText(/Directory is not writable/)
    fireEvent.click(screen.getByRole('button', { name: 'Select folder' }))

    await expect(selection).resolves.toEqual(['/home/me'])
  })
})
