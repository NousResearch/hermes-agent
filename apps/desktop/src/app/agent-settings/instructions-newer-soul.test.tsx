import { QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'
import { queryClient } from '@/lib/query-client'

import { AgentInstructionsSettings } from './settings-general'

// SOUL.md has several writers (this page, the chat list's Edit dialog, the agent itself). #175938

vi.mock('@/components/chat/code-editor', () => ({
  CodeEditor: ({ initialValue, onChange }: { initialValue: string; onChange: (value: string) => void }) => (
    <textarea aria-label="SOUL.md" defaultValue={initialValue} onChange={event => onChange(event.target.value)} />
  )
}))

const OWNER = { connectionId: 'local', profile: 'qa-bot' }
let file = ''

const mount = () =>
  render(
    <MemoryRouter>
      <QueryClientProvider client={queryClient}>
        <AgentInstructionsSettings owner={OWNER} />
      </QueryClientProvider>
    </MemoryRouter>
  )

const editor = async () => (await screen.findByRole('textbox', { name: 'SOUL.md' })) as HTMLTextAreaElement
const save = () => fireEvent.click(screen.getByRole('button', { name: en.profiles.saveSoul }))

beforeEach(() => {
  file = 'persona'
  queryClient.clear()
  ;(window as { hermesDesktop?: unknown }).hermesDesktop = {
    api: async ({ body, method }: { body?: { content: string }; method?: string }) => {
      if (method === 'PUT') {
        file = body!.content

        return { ok: true }
      }

      return { content: file, exists: true }
    }
  }
})

afterEach(() => {
  cleanup()
  delete (window as { hermesDesktop?: unknown }).hermesDesktop
})

it('reopens on the text another editor saved, and saving there keeps it', async () => {
  const first = mount()
  expect((await editor()).value).toBe('persona')
  first.unmount()

  file = 'persona MARKER-1'
  mount()
  const reopened = await editor()
  fireEvent.change(reopened, { target: { value: `${reopened.value} word` } })
  save()

  await waitFor(() => expect(file).not.toBe('persona MARKER-1'))
  expect(file).toBe('persona MARKER-1 word')
})

it('does not replace a file that changed while the page was open until the user chooses', async () => {
  mount()
  fireEvent.change(await editor(), { target: { value: 'persona mine' } })
  file = 'persona theirs'
  save()

  const discard = await screen.findByRole('button', { name: en.preview.discardReload })
  expect(file).toBe('persona theirs')
  expect((await editor()).value).toBe('persona mine')

  fireEvent.click(discard)
  await waitFor(async () => expect((await editor()).value).toBe('persona theirs'))

  fireEvent.change(await editor(), { target: { value: 'persona both' } })
  save()
  await waitFor(() => expect(file).toBe('persona both'))
})
