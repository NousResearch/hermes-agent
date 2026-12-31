import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { isTourActive, startTour } from '@/lib/tour/run-tour'
import { $confirmRequest, confirm } from '@/store/confirm'

import type { AppQuestionEvent } from '../../electron/app-question'

import { AppQuestionHost } from './app-question-host'
import { ConfirmHost } from './confirm-host'

const desktop = window as unknown as { hermesDesktop?: unknown }
const original = desktop.hermesDesktop
const reply = vi.fn()
let ask: (question: AppQuestionEvent) => void
let host: ReturnType<typeof render>
const PROMPT = { buttons: ['Cancel', 'Quit Without Saving'], detail: '• notes.md', message: 'Unsaved changes' } as const
const answers = () => reply.mock.calls.map(([id, answer]) => `${id} ${answer}`)

beforeEach(() => {
  reply.mockClear()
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

it('ends a tour, which would cover the question', async () => {
  await act(() => startTour([{ text: 'Look here' }]))
  expect(isTourActive()).toBe(true)
  ask({ id: 1, prompt: PROMPT })
  await waitFor(() => expect(isTourActive()).toBe(false))
})
