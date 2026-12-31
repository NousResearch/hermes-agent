import { AssistantRuntimeProvider, type ThreadMessageLike, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { useLayoutEffect } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { clearSessionDraft, takeSessionDraft } from '@/store/composer'
import { DRAFT_STASH_STORAGE_KEY } from '@/store/composer-draft-stash'
import { $shellChoice } from '@/store/shell-variant'

import { TYPING_STORE_IDLE_MS } from './composer-store-writer'
import type { ChatBarProps } from './types'

import { ChatBar } from './index'

const messages: ThreadMessageLike[] = []
const state: ChatBarProps['state'] = {
  model: { canSwitch: false, model: '', provider: '' },
  tools: { enabled: false, label: '' },
  voice: { active: false, enabled: false }
}
const first = 'ime-burst-a'
const second = 'ime-burst-b'

function Chat({
  scope,
  observe,
  submit
}: {
  scope: string
  observe: (text: string) => void
  submit: ChatBarProps['onSubmit']
}) {
  const runtime = useExternalStoreRuntime({ messages, convertMessage: m => m, isRunning: false, onNew: async () => {} })
  useLayoutEffect(() => {
    const composer = runtime.thread.composer
    return composer.subscribe(() => observe(composer.getState().text))
  }, [observe, runtime])
  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <MemoryRouter>
        <I18nProvider configClient={null} initialLocale="en">
          <ChatBar
            busy={false}
            disabled={false}
            gateway={null}
            onCancel={() => {}}
            onSubmit={submit}
            queueSessionKey={scope}
            sessionId={scope}
            state={state}
          />
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

function mount() {
  vi.useFakeTimers()
  $shellChoice.set(true)
  const publications: string[] = []
  const observe = (text: string) => {
    if (text !== (publications.at(-1) ?? '')) {
      publications.push(text)
    }
  }
  const submit = vi.fn<ChatBarProps['onSubmit']>(async () => true)
  const chat = (scope: string) => <Chat observe={observe} scope={scope} submit={submit} />
  const view = render(chat(first))
  const editor = () => view.container.querySelector<HTMLElement>("[data-slot='composer-rich-input']")!
  const commit = (prefix: string, word: string) => {
    const e = editor()
    fireEvent.compositionStart(e)
    e.textContent = `${prefix}pin`
    fireEvent.input(e, { data: 'pin', inputType: 'insertCompositionText', isComposing: true })
    fireEvent.keyDown(e, { key: 'Enter', isComposing: true })
    e.textContent = prefix + word
    fireEvent.compositionEnd(e, { data: word }) // no trailing input event required
  }
  return { commit, editor, publications, show: (scope: string) => view.rerender(chat(scope)), submit }
}

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  clearSessionDraft(first)
  clearSessionDraft(second)
  $shellChoice.set(null)
})

it('coalesces consecutive Chinese commits without publishing preedit or delaying the first send edge', async () => {
  const { commit, editor, publications, submit } = mount()
  let text = ''
  for (const word of ['你', '好', '世', '界', '早', '安']) {
    commit(text, word)
    text += word
    await act(async () => {
      await vi.advanceTimersByTimeAsync(20)
    })
    expect(editor().textContent).toBe(text)
    expect(editor().closest('form')?.querySelector<HTMLButtonElement>('button[type="submit"]')?.disabled).toBe(false)
  }
  expect(submit).not.toHaveBeenCalled()
  expect(publications).toEqual(['你'])
  await act(async () => {
    await vi.advanceTimersByTimeAsync(TYPING_STORE_IDLE_MS)
  })
  expect(publications).toEqual(['你', text])
})

it('keeps pending committed words with their chat and sends the full text once before idle', async () => {
  const { commit, editor, show, submit } = mount()
  commit('', '我')
  commit('我', '的草稿')
  show(second)
  expect(takeSessionDraft(first).text).toBe('我的草稿')
  expect(editor().textContent).toBe('')
  commit('', '另一')
  show(first)
  expect(editor().textContent).toBe('我的草稿')
  commit('我的草稿', '已就绪')
  fireEvent.keyDown(editor(), { key: 'Enter', keyCode: 229, isComposing: false })
  expect(submit).not.toHaveBeenCalled()
  fireEvent.keyDown(editor(), { key: 'Enter', keyCode: 13, isComposing: false })
  await act(async () => {
    await vi.advanceTimersByTimeAsync(TYPING_STORE_IDLE_MS + 1)
  })
  expect(submit).toHaveBeenCalledTimes(1)
  expect(submit.mock.calls[0]?.[0]).toBe('我的草稿已就绪')
  expect(editor().textContent).toBe('')
  expect(takeSessionDraft(second).text).toBe('另一')
})

it('keeps the Portal placeholder edge synchronous when an IME puts a full-width space in an emptied box', async () => {
  const { editor, publications } = mount()
  const e = editor()
  // Chromium leaves one newline behind after select-all and delete.
  e.textContent = '\n'
  fireEvent.input(e, { inputType: 'deleteContentBackward' })
  await act(async () => {
    await vi.advanceTimersByTimeAsync(30)
  })
  expect(e.closest('form')?.querySelector("[data-slot='portal-composer-placeholder']")).toBeTruthy()
  fireEvent.compositionStart(e)
  e.textContent = '\u3000'
  fireEvent.compositionEnd(e, { data: '\u3000' })
  await act(async () => {})
  expect(publications.at(-1)).toBe('\u3000')
  expect(e.closest('form')?.querySelector("[data-slot='portal-composer-placeholder']")).toBeNull()
})

it('keeps a draft of only line breaks when the chat is left and opened again', async () => {
  const { editor, show } = mount()
  const hint = () => editor().closest('form')?.querySelector("[data-slot='portal-composer-placeholder']")
  const e = editor()
  // Two Shift+Enters as Chromium writes them: the breaks, then the break the caret sits on.
  e.innerHTML = '\n\n<br>'
  fireEvent.input(e, { inputType: 'insertLineBreak' })
  show(second)
  expect(hint()).toBeTruthy()
  show(first)
  await act(async () => {
    await vi.advanceTimersByTimeAsync(TYPING_STORE_IDLE_MS)
  })
  expect(editor().querySelectorAll('br')).toHaveLength(3)
  expect(hint()).toBeNull()
})

it('shows the hint over an older saved draft that holds only the break of an emptied box', async () => {
  const { editor, publications, show } = mount()
  // As an older window left it: one break, saved after this window's own copy.
  window.localStorage.setItem(
    DRAFT_STASH_STORAGE_KEY,
    JSON.stringify({ drafts: { [second]: { at: Date.now() + 1_000, text: '\n' } } })
  )
  window.dispatchEvent(new StorageEvent('storage', { key: DRAFT_STASH_STORAGE_KEY }))
  expect(takeSessionDraft(second).text).toBe('\n')
  show(second)
  await act(async () => {
    await vi.advanceTimersByTimeAsync(TYPING_STORE_IDLE_MS)
  })
  expect(publications).not.toContain('\n')
  expect(editor().closest('form')?.querySelector("[data-slot='portal-composer-placeholder']")).toBeTruthy()
})
