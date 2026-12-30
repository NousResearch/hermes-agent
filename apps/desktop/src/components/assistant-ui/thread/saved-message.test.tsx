import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, expect, it } from 'vitest'

import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '@/app/chat/composer/scope'
import { PRIMARY_SESSION_VIEW, SessionViewProvider } from '@/app/chat/session-view'
import { readSavedMessages, setSavedMessagesEnabled } from '@/store/saved-messages'

import {
  assistantMessage,
  createdAt,
  stubThreadEnvironment,
  stubThreadViewportSize,
  ThreadRuntime,
  userMessage
} from '../test-utils'

import { SavedMessageProvider } from './saved-message'

import { Thread } from '.'

stubThreadEnvironment()
stubThreadViewportSize()

afterEach(() => {
  cleanup()
  localStorage.clear()
  setSavedMessagesEnabled(true)
})

it('toggles both roles in the owning transcript and hides controls without erasing saved rows', async () => {
  const owner = { connectionId: 'studio', profile: 'work', targetProfile: 'backend' }
  const $storedId = atom<string | null>('one')
  const messages = [userMessage(), assistantMessage()]
  messages.forEach((message, index) => {
    message.metadata.custom.rowId = 41 + index
  })
  render(
    <SessionViewProvider value={{ ...PRIMARY_SESSION_VIEW, $storedId, $transcriptStoredId: $storedId }}>
      <ComposerScopeProvider
        value={{ ...MAIN_COMPOSER_SCOPE, connectionId: owner.connectionId, profile: owner.targetProfile }}
      >
        <SavedMessageProvider owner={owner}>
          <ThreadRuntime messages={messages}>
            <Thread />
          </ThreadRuntime>
        </SavedMessageProvider>
      </ComposerScopeProvider>
    </SessionViewProvider>
  )
  const actions = await screen.findAllByRole('button', { name: 'Save message' })
  expect(actions).toHaveLength(2)
  actions.forEach(button => fireEvent.click(button))
  expect(readSavedMessages({ connectionId: owner.connectionId, profile: owner.targetProfile })).toEqual([])
  expect(readSavedMessages(owner)).toMatchObject([
    { rowId: 42, role: 'assistant', preview: 'done', timestamp: createdAt.getTime() },
    { rowId: 41, role: 'user', sessionId: 'one' }
  ])
  fireEvent.click(screen.getAllByRole('button', { name: 'Remove bookmark' })[0])
  await act(async () => {
    setSavedMessagesEnabled(false)
  })
  expect(screen.queryByRole('button', { name: 'Save message' })).toBeNull()
  expect(screen.queryByRole('button', { name: 'Remove bookmark' })).toBeNull()
  expect(readSavedMessages(owner)).toMatchObject([{ rowId: 42 }])
})
it('does not save under the primary connection displayed for a profile-only owner', async () => {
  const $storedId = atom<string | null>('one')
  const message = userMessage()
  message.metadata.custom.rowId = 41
  render(
    <SessionViewProvider value={{ ...PRIMARY_SESSION_VIEW, $storedId, $transcriptStoredId: $storedId }}>
      <ComposerScopeProvider
        value={{ ...MAIN_COMPOSER_SCOPE, connectionId: 'local', profile: 'work', profileOnly: true }}
      >
        <SavedMessageProvider owner="work">
          <ThreadRuntime messages={[message]}>
            <Thread />
          </ThreadRuntime>
        </SavedMessageProvider>
      </ComposerScopeProvider>
    </SessionViewProvider>
  )
  expect(await screen.findByText('edit me please')).toBeTruthy()
  expect(screen.queryAllByRole('button', { name: 'Save message' })).toHaveLength(0)
})
