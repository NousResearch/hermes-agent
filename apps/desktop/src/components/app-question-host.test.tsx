import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { isTourActive, startTour } from '@/lib/tour/run-tour'
import { installAppQuestionInputGate } from '@/store/app-question'
import { $confirmRequest, confirm } from '@/store/confirm'
import { clearAllPrompts, setSudoRequest } from '@/store/prompts'

import type { AppQuestionEvent } from '../../electron/app-question'

import { AppQuestionHost } from './app-question-host'
import { ConfirmHost } from './confirm-host'
import { PromptOverlays } from './prompt-overlays'

const desktop = window as unknown as { hermesDesktop?: unknown }
const original = desktop.hermesDesktop
const reply = vi.fn()
let ask: (question: AppQuestionEvent) => void
let host: ReturnType<typeof render>
let removeGate: () => void
const PROMPT = { buttons: ['Cancel', 'Quit Without Saving'], detail: '• notes.md', message: 'Unsaved changes' } as const
const answers = () => reply.mock.calls.map(([id, answer]) => `${id} ${answer}`)

beforeEach(() => {
  reply.mockClear()
  removeGate = installAppQuestionInputGate()
  desktop.hermesDesktop = {
    onAppQuestion: (callback: typeof ask) => {
      ask = question => act(() => callback(question))

      return () => undefined
    },
    replyToAppQuestion: reply
  }
  host = render(
    <>
      <ConfirmHost />
      <AppQuestionHost />
    </>
  )
})

afterEach(() => {
  cleanup()
  removeGate()
  $confirmRequest.set(null)
  desktop.hermesDesktop = original
})

it.each([
  ['Quit Without Saving', 'confirm'],
  ['Cancel', 'keep']
])('shows the question, says so, and answers %s first', async (button, answer) => {
  ask({ id: 7, prompt: PROMPT })
  expect((await screen.findByRole('dialog')).textContent).toContain('• notes.md')
  expect(answers()).toEqual(['7 shown'])

  fireEvent.click(screen.getByRole('button', { name: button }))
  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
  expect(answers()[1]).toBe(`7 ${answer}`)
})

it('opens on the safe answer, where Enter does not throw anything away', async () => {
  ask({ id: 1, prompt: PROMPT })
  const cancel = await screen.findByRole('button', { name: 'Cancel' })
  await waitFor(() => expect(window.document.activeElement).toBe(cancel))
  fireEvent.keyDown(cancel, { key: 'Enter' })
  expect(answers()).toEqual(['1 shown'])
})

it('says that the question is still up when asked again, without opening another', async () => {
  ask({ id: 1, prompt: PROMPT })
  const dialog = await screen.findByRole('dialog')
  ask({ id: 1, prompt: PROMPT })
  expect(answers()).toEqual(['1 shown', '1 shown'])
  expect(screen.getByRole('dialog')).toBe(dialog)
})

it('stays closed when asked again just after the answer', async () => {
  ask({ id: 1, prompt: PROMPT })
  fireEvent.click(await screen.findByRole('button', { name: 'Cancel' }))
  ask({ id: 1, prompt: PROMPT })
  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
  expect(answers().filter(one => one === '1 shown')).toHaveLength(1)
})

it('says that the dialog is gone when the shell goes away without an answer', () => {
  ask({ id: 1, prompt: PROMPT })
  host.unmount()
  expect(answers()).toEqual(['1 shown', '1 gone'])
})

it('is taken back by its own id only, and leaves another question alone', async () => {
  act(() => void confirm({ title: 'Delete it?' }))
  ask({ id: 2, prompt: PROMPT })
  ask({ id: 1 })
  expect(screen.getByText('Unsaved changes')).toBeTruthy()

  ask({ id: 2 })
  await waitFor(() => expect(screen.queryByText('Unsaved changes')).toBeNull())
  expect($confirmRequest.get()?.title).toBe('Delete it?')
})

it('keeps a confirm that comes later waiting, and its keys with the question', async () => {
  ask({ id: 1, prompt: PROMPT })
  let isAllowed: boolean | undefined
  act(() => void confirm({ title: 'Allow the plugin?' }).then(ok => (isAllowed = ok)))
  expect(screen.queryByText('Allow the plugin?')).toBeNull()
  const cancel = screen.getByRole('button', { name: 'Cancel' })
  await waitFor(() => expect(window.document.activeElement).toBe(cancel))

  fireEvent.click(cancel)
  const later = await screen.findByText('Allow the plugin?')
  expect(isAllowed).toBeUndefined()
  fireEvent.keyDown(later, { key: 'Enter' })
  await waitFor(() => expect(isAllowed).toBe(true))
})

it('keeps the password prompt of a running chat waiting too', async () => {
  render(<PromptOverlays sessionId="s1" />)
  ask({ id: 1, prompt: PROMPT })
  const cancel = await screen.findByRole('button', { name: 'Cancel' })
  await waitFor(() => expect(window.document.activeElement).toBe(cancel))

  act(() => setSudoRequest({ requestId: 'sudo', sessionId: 's1' }))
  expect(window.document.querySelector('input[type=password]')).toBeNull()
  expect(window.document.activeElement).toBe(cancel)

  fireEvent.click(cancel)
  await waitFor(() => expect(window.document.activeElement).toBe(window.document.querySelector('input[type=password]')))
  expect(window.document.activeElement?.tagName).toBe('INPUT')
  act(() => clearAllPrompts())
})

it('lets no key and no mouse back button past it, and takes Escape as staying', async () => {
  const behind = vi.fn((event: Event) => event.stopPropagation())
  const events = ['keydown', 'mousedown', 'mouseup']
  events.forEach(name => window.addEventListener(name, behind, { capture: true }))

  try {
    ask({ id: 1, prompt: PROMPT })
    const cancel = await screen.findByRole('button', { name: 'Cancel' })
    fireEvent.keyDown(cancel, { ctrlKey: true, key: 'k' })
    // Not prevented: the browser still presses the focused button.
    expect(fireEvent.keyDown(cancel, { key: ' ' })).toBe(true)
    expect(fireEvent.mouseDown(cancel, { button: 3 })).toBe(false)

    fireEvent.keyDown(cancel, { key: 'Escape' })
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
    expect(answers()[1]).toBe('1 keep')
    expect(fireEvent.mouseUp(window, { button: 3 })).toBe(false)
    expect(behind).not.toHaveBeenCalled()

    fireEvent.keyDown(window, { ctrlKey: true, key: 'k' })
    fireEvent.mouseDown(window, { button: 3 })
    expect(behind).toHaveBeenCalledTimes(2)
  } finally {
    events.forEach(name => window.removeEventListener(name, behind, { capture: true }))
  }
})

it('leaves a dialog that was open already where it is', async () => {
  act(() => void confirm({ title: 'Delete it?' }))
  await screen.findByText('Delete it?')
  ask({ id: 1, prompt: PROMPT })
  expect(screen.getByText('Delete it?')).toBeTruthy()
  expect(screen.getByText('Unsaved changes')).toBeTruthy()
})

it.each(['before', 'after'])('ends a tour that starts %s it, which would cover the question', async when => {
  const start = async () => {
    await act(() => startTour([{ text: 'Look here' }]))
    expect(when === 'after' || isTourActive()).toBe(true)
  }

  if (when === 'before') {
    await start()
  }

  ask({ id: 1, prompt: PROMPT })

  if (when === 'after') {
    await start()
  }

  await waitFor(() => expect(isTourActive()).toBe(false))
})
