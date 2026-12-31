import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $confirmRequest, confirm } from '@/store/confirm'

import type { AppQuestionEvent } from '../../electron/app-question'

import { AppQuestionHost } from './app-question-host'
import { ConfirmHost } from './confirm-host'

const desktop = window as unknown as { hermesDesktop?: unknown }
const original = desktop.hermesDesktop
const reply = vi.fn()
let ask: (question: AppQuestionEvent) => void
const PROMPT = { buttons: ['Cancel', 'Quit Without Saving'], detail: '• notes.md', message: 'Unsaved changes' } as const

beforeEach(() => {
  reply.mockClear()
  desktop.hermesDesktop = {
    onAppQuestion: (callback: typeof ask) => {
      ask = question => act(() => callback(question))

      return () => undefined
    },
    replyToAppQuestion: reply
  }
  render(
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
])('shows the question, says so, and reports %s', async (button, answer) => {
  ask({ id: 7, prompt: PROMPT })
  expect((await screen.findByRole('dialog')).textContent).toContain('• notes.md')
  expect(reply.mock.calls).toEqual([[7, 'shown']])

  fireEvent.click(screen.getByRole('button', { name: button }))
  await waitFor(() => expect(reply).toHaveBeenLastCalledWith(7, answer))
})

it('opens on the safe answer, where Enter does not throw anything away', async () => {
  ask({ id: 1, prompt: PROMPT })
  const cancel = await screen.findByRole('button', { name: 'Cancel' })
  await waitFor(() => expect(window.document.activeElement).toBe(cancel))
  fireEvent.keyDown(cancel, { key: 'Enter' })
  expect(reply).not.toHaveBeenCalledWith(1, 'confirm')
})

it('takes back its own question and no other', async () => {
  ask({ id: 1, prompt: PROMPT })
  await screen.findByRole('dialog')
  ask({ id: 1 })
  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())

  act(() => void confirm({ title: 'Delete it?' }))
  ask({ id: 1 })
  expect($confirmRequest.get()?.title).toBe('Delete it?')
})

it('leaves the question to the native box while another action is running in the dialog', async () => {
  act(() => void confirm({ onConfirm: () => new Promise(() => undefined), title: 'Delete it?' }))
  fireEvent.click(await screen.findByRole('button', { name: /confirm/i }))
  ask({ id: 1, prompt: PROMPT })
  expect(reply).not.toHaveBeenCalled()
  expect($confirmRequest.get()?.title).toBe('Delete it?')
})
