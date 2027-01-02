// @vitest-environment jsdom
import { cleanup, render } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { DeleteChatDescription } from '@/app/chat/sidebar/delete-chat-description'

import { $confirmRequest, confirm, runConfirm, settleConfirm } from './confirm'
import { $previewTabs, closeRightRail, openPreview } from './preview'
import { askingPages } from './preview-chat-delete'
import { noteLivePage } from './preview-page-close'

const unsaved = vi.fn(async (_guests: number[], _popped: string[]) => true)

/** A page that holds something, open in `chat`. */
function openForm() {
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { previewPagesUnsaved: unsaved } })
  const url = 'https://docs.example/form'
  openPreview({ kind: 'url', label: '', source: url, url }, 'chat')
  noteLivePage($previewTabs.get()[0].id, { ask: run => run(), guestId: () => 7 })
  const remove = vi.fn(async (_id: string) => undefined)

  return { remove, removeChat: askingPages(remove) }
}

afterEach(() => {
  cleanup()
  settleConfirm(false)
  closeRightRail()
  Reflect.deleteProperty(window, 'hermesDesktop')
})

it('asks before the unsaved page of a deleted chat goes, and only then', async () => {
  const { remove, removeChat } = openForm()

  await removeChat('other-chat')
  expect(remove).toHaveBeenCalledExactlyOnceWith('other-chat')
  remove.mockClear()

  for (const leaves of [false, true]) {
    const removed = removeChat('chat')
    await vi.waitFor(() => expect($confirmRequest.get()?.title).toBe('Leave this page?'))
    settleConfirm(leaves)
    await removed
    expect(remove).toHaveBeenCalledTimes(leaves ? 1 : 0)
  }

  expect(unsaved).toHaveBeenCalledWith([7], [])
  unsaved.mockResolvedValueOnce(false)
  await removeChat('chat')
  expect(remove).toHaveBeenCalledTimes(2)
})

it('says it in "Delete chat?", which is then the only question', async () => {
  const { remove, removeChat } = openForm()
  const { findByText } = render(<DeleteChatDescription sessionId="chat" text="Gone for good." />)
  expect(await findByText(/Gone for good\. Deleting this chat closes its page/)).toBeTruthy()

  void confirm({ onConfirm: async () => removeChat('chat'), title: 'Delete chat?' })
  await runConfirm($confirmRequest.get()!)
  expect(remove).toHaveBeenCalledOnce()
})
