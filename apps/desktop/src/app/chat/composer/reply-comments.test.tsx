// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { UserMessageText } from '@/components/assistant-ui/thread/user-message-text'
import {
  $replyCommentBox,
  $replyComments,
  migrateReplyComments,
  openReplyComment,
  replyCommentsFor,
  type ReplySelection,
  setReplyCommentText
} from '@/store/reply-comments'
import { $replyTargets, replyTargetFor, setReplyTarget } from '@/store/reply-target'

import { ReplyComments } from './reply-comments'
import { sendWithReplyComments } from './reply-comments-draft'
import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from './scope'

const passage = (quote: string, messageId = 'a1'): ReplySelection => ({
  quote,
  reply: { author: 'assistant', excerpt: quote.replace(/\s+/g, ' '), messageId },
  sessionKey: 'chat-1'
})

const onSend = vi.fn()

const mount = () =>
  render(
    <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, sessionKey: 'chat-1' }}>
      <ReplyComments onSend={onSend} sessionKey="chat-1" />
    </ComposerScopeProvider>
  )

const input = () => screen.getByRole('textbox', { name: 'Add an optional comment…' })

async function comment(quote: string, text: string, key: object = { key: 'Enter' }) {
  openReplyComment(passage(quote))
  fireEvent.change(await screen.findByRole('textbox', { name: 'Add an optional comment…' }), { target: { value: text } })
  fireEvent.keyDown(input(), key)
}

/** What a send hands over: the text put in the composer, with the quote it carries. */
function sent(draft = '', canSend = true) {
  const load = vi.fn()
  const send = vi.fn()

  sendWithReplyComments(() => ({ canSend, draft, load, sessionKey: 'chat-1' }))(send)()
  expect(send).toHaveBeenCalledOnce()

  return load.mock.calls[0]?.[0] as string | undefined
}

beforeEach(() => {
  localStorage.clear()
  $replyComments.set({})
  $replyCommentBox.set(null)
  $replyTargets.set({})
  onSend.mockClear()
})

afterEach(cleanup)

describe('comments on selected passages', () => {
  it('saves several with Enter and sends them as one message, each under its own quote', async () => {
    mount()
    await comment('paint the shed', 'which colour?')
    await comment('check the\nropes', 'done yesterday')

    const list = screen.getByRole('list', { name: 'Comments to send' })

    expect(within(list).getAllByRole('listitem').map(row => row.textContent)).toEqual([
      'paint the shedwhich colour?',
      'check the ropesdone yesterday'
    ])
    expect(onSend).not.toHaveBeenCalled()

    expect(sent('Two notes:')).toBe(
      'Two notes:\n\n> paint the shed\n\nwhich colour?\n\n> check the\n> ropes\n\ndone yesterday'
    )
    expect(replyCommentsFor('chat-1')).toEqual([])
    expect(replyTargetFor('chat-1')).toBeUndefined()
  })

  it('Cmd+Enter saves the comment and sends', async () => {
    mount()
    await comment('paint the shed', 'which colour?', { key: 'Enter', metaKey: true })

    expect(onSend).toHaveBeenCalledOnce()
    expect(replyCommentsFor('chat-1')).toMatchObject([{ comment: 'which colour?' }])
  })

  it('edits, removes and cancels', async () => {
    mount()
    await comment('one', 'first')
    await comment('two', 'second')

    fireEvent.click(screen.getByRole('button', { name: 'Edit comment: first' }))
    fireEvent.change(input(), { target: { value: 'changed' } })
    fireEvent.keyDown(input(), { key: 'Enter' })
    expect(replyCommentsFor('chat-1').map(entry => entry.comment)).toEqual(['changed', 'second'])

    fireEvent.click(screen.getAllByRole('button', { name: 'Remove comment' })[0]!)
    expect(replyCommentsFor('chat-1').map(entry => entry.comment)).toEqual(['second'])

    openReplyComment(passage('three'))
    fireEvent.click(await screen.findByRole('button', { name: 'Cancel' }))
    expect(replyCommentsFor('chat-1')).toHaveLength(1)
  })

  it('keeps the words of a box still open when another passage is chosen', async () => {
    mount()
    openReplyComment(passage('one'))
    fireEvent.change(await screen.findByRole('textbox'), { target: { value: 'half written' } })
    openReplyComment(passage('two'))

    expect(replyCommentsFor('chat-1')).toMatchObject([{ comment: 'half written', quote: 'one' }])
  })

  it('sends one short comment as an ordinary reply, unless a quote is already pending', async () => {
    mount()
    await comment('paint the shed', 'which colour?')
    expect(sent()).toBe('which colour?')
    expect(replyTargetFor('chat-1')).toMatchObject({ excerpt: 'paint the shed', messageId: 'a1' })

    setReplyTarget('chat-1', { author: 'user', excerpt: 'mine', messageId: 'u1' })
    await comment('paint the shed', 'which colour?')
    expect(sent()).toBe('> paint the shed\n\nwhich colour?')
    expect(replyTargetFor('chat-1')).toMatchObject({ messageId: 'u1' })
  })

  it('stays in the list for a slash command or a send that cannot go', async () => {
    mount()
    await comment('one', 'first')

    expect(sent('/status')).toBeUndefined()
    expect(sent('hello', false)).toBeUndefined()
    expect(replyCommentsFor('chat-1')).toHaveLength(1)
  })

  it('never turns a quoted reference into an attachment', async () => {
    mount()
    await comment('open @file:notes.md and @diff', '')

    expect(sent()).toBe('> open \uff20file:notes.md and \uff20diff')
  })

  it('keeps each chat to its own comments, and brings them back after a restart', async () => {
    mount()
    await comment('one', 'first')
    openReplyComment({ ...passage('two'), sessionKey: 'chat-2' })
    setReplyCommentText('still typing')
    window.dispatchEvent(new Event('pagehide'))
    vi.resetModules()

    const restarted = await import('@/store/reply-comments')

    expect(restarted.replyCommentsFor('chat-1')).toMatchObject([{ comment: 'first', quote: 'one' }])
    expect(restarted.replyCommentsFor('chat-2')).toMatchObject([{ comment: 'still typing', quote: 'two' }])

    restarted.clearReplyComments('chat-1')
    vi.resetModules()
    expect((await import('@/store/reply-comments')).replyCommentsFor('chat-1')).toEqual([])
  })

  it('shows what another window changed in the same chat', async () => {
    mount()
    await comment('one', 'first')

    const key = 'hermes:reply-comments:v1:chat-1'

    window.dispatchEvent(new StorageEvent('storage', { key, newValue: null }))
    expect(replyCommentsFor('chat-1')).toEqual([])

    window.dispatchEvent(new StorageEvent('storage', { key, newValue: localStorage.getItem(key) }))
    expect(replyCommentsFor('chat-1')).toMatchObject([{ comment: 'first' }])

    window.dispatchEvent(new StorageEvent('storage', { key, newValue: '{not json' }))
    expect(replyCommentsFor('chat-1')).toEqual([])
  })

  it('follows its chat when the composer key rotates', async () => {
    mount()
    await comment('one', 'first')
    migrateReplyComments('chat-1', 'stored-1')

    expect(replyCommentsFor('chat-1')).toEqual([])
    expect(replyCommentsFor('stored-1')).toMatchObject([{ comment: 'first', sessionKey: 'stored-1' }])
  })
})

describe('a sent message with quotes', () => {
  it('draws each quote apart from its comment, and leaves > inside a code block alone', () => {
    const { container } = render(<UserMessageText text={'> one\n> ```\n\nfirst\n\n> two\n\nsecond\n```\n> code\n```'} />)
    const texts = (slot: string) => [...container.querySelectorAll(`[data-slot="${slot}"]`)].map(node => node.textContent)

    expect(texts('aui_user-quote')).toEqual(['one\n```', 'two'])
    expect(texts('aui_user-inline-text').map(text => text?.trim())).toEqual(['first', 'second'])
    expect(texts('aui_user-fence')).toEqual(['> code\n'])
  })
})
