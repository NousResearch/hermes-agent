import { useStore } from '@nanostores/react'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { useLayoutEffect } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { libraryRow } from '@/app/library/library-items.test-util'
import { $routineSelection } from '@/app/routines/routines-store'
import type { CronJob } from '@/hermes'
import { $artifactRegistry, upsertArtifact } from '@/store/artifacts'
import { $chatItemsOpen } from '@/store/chat-items'
import { beginCronJobsRequest, commitCronJobsRequest, invalidateCronJobsRequests } from '@/store/cron'
import { setInterfaceMode } from '@/store/interface-mode'
import { _resetLibraryItemsForTests } from '@/store/library-items'
import { $overviewOpen, closeOverviewPane } from '@/store/overview-pane'
import { $messages, setSelectedStoredSessionId, setSessions } from '@/store/session'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { $shellChoice } from '@/store/shell-variant'
import type { SessionInfo } from '@/types/hermes'

import { useChatOwner } from '../use-chat-owner'

import { ChatItemsButton } from './chat-items-button'
import { ChatItemsPane } from './chat-items-pane'

const getLibraryItems = vi.hoisted(() => vi.fn())

vi.mock('@/api/library-items', () => ({ getLibraryItems }))

/** The replies the window holds for the chat on screen: where its web links are read from. */
const said = (text: string) =>
  $messages.set([{ id: 'reply', parts: [{ text, type: 'text' }], role: 'assistant', timestamp: 10 } as never])
vi.mock('@/app/chat/right-rail/preview-artifact', () => ({
  ArtifactPreview: ({ target }: { target: { label: string } }) => <p>Preview of {target.label}</p>
}))

const row = (id: string, title: string) =>
  ({ id, title, profile: 'default', last_active: 50, message_count: 3, started_at: 1 }) as SessionInfo

const PAGE = `<!doctype html><html><head><title>Status page</title></head><body>${'<p>Week in review.</p>'.repeat(12)}</body></html>`

beforeEach(() => {
  // jsdom has no layout: the tab bar scrolls a tapped tab into view.
  Element.prototype.scrollIntoView = vi.fn()
  $shellChoice.set(true)
  setInterfaceMode('advanced')
  setSessions([row('busy', 'Launch plan'), row('quiet', 'Small talk')])
  getLibraryItems.mockResolvedValue({
    items: ['/out/cover.png', '/out/plan.md'].map(path =>
      libraryRow(path, { session_id: 'busy', session_title: 'Launch plan' })
    )
  })
  upsertArtifact('busy', { kind: 'html', language: 'html', title: 'Status page' }, PAGE)
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  $artifactRegistry.set({})
  $chatItemsOpen.set(false)
  commitCronJobsRequest(beginCronJobsRequest('\u0000all'), [])
  invalidateCronJobsRequests()
  $routineSelection.set(null)
  setSelectedStoredSessionId(null)
  setSessions([])
  setInterfaceMode('advanced')
  window.localStorage.clear()
  _resetLibraryItemsForTests()
  $messages.set([])
  vi.clearAllMocks()
})

it('lists the focused chat’s artifacts, its files from the list the Library shares and its web links, by tab', async () => {
  setSelectedStoredSessionId('busy')
  said('The plan is at https://example.com/brief')
  render(<ChatItemsPane />)

  const tabs = await screen.findByRole('tablist', { name: 'Chat items' })
  await waitFor(() => expect(within(tabs).getByRole('tab', { name: /All,\s*4/ })).toBeTruthy())
  expect(screen.getByRole('button', { name: /Status page/ })).toBeTruthy()
  expect(screen.getByRole('button', { name: /plan\.md/ })).toBeTruthy()
  expect(screen.getByRole('link', { name: /example\.com/ })).toBeTruthy()

  fireEvent.click(within(tabs).getByRole('tab', { name: /Web/ }))
  expect(screen.queryByRole('button', { name: /plan\.md/ })).toBeNull()
  expect(screen.getByRole('link', { name: /example\.com/ })).toBeTruthy()
  // One list was asked for, and no transcript.
  expect(getLibraryItems).toHaveBeenCalledTimes(1)
})

it('opens an artifact inside the pane and goes back to the list', async () => {
  setSelectedStoredSessionId('busy')
  render(<ChatItemsPane />)

  fireEvent.click(await screen.findByRole('button', { name: /Status page/ }))
  expect(screen.getByText('Preview of Status page')).toBeTruthy()

  fireEvent.click(screen.getByRole('button', { name: 'All items' }))
  expect(await screen.findByRole('tablist', { name: 'Chat items' })).toBeTruthy()
})

it('says so when the chat has nothing yet', async () => {
  setSelectedStoredSessionId('quiet')
  render(<ChatItemsPane />)

  await waitFor(() => expect(getLibraryItems).toHaveBeenCalled())
  expect(screen.getByText('Nothing here yet')).toBeTruthy()
})

it('lists the routines of the chat’s agent first, and opens one on the Routines page', async () => {
  said('The plan is at https://example.com/brief')
  const routine = (id: string, name: string, profile: string) =>
    ({ enabled: true, id, name, profile, schedule: { kind: 'interval', minutes: 60 } }) as CronJob

  commitCronJobsRequest(beginCronJobsRequest('\u0000all'), [
    routine('brief', 'Morning brief', 'default'),
    routine('other', 'Someone else’s', 'ops')
  ])
  setSelectedStoredSessionId('busy')
  render(
    <MemoryRouter>
      <ChatItemsPane />
    </MemoryRouter>
  )

  const tabs = await screen.findByRole('tablist', { name: 'Chat items' })
  await waitFor(() => expect(within(tabs).getByRole('tab', { name: /All,\s*5/ })).toBeTruthy())
  expect(within(tabs).getAllByRole('tab')[1].textContent).toMatch(/1$/)
  expect(screen.queryByRole('button', { name: /Someone else/ })).toBeNull()

  fireEvent.click(screen.getByRole('button', { name: /Morning brief/ }))
  expect($routineSelection.get()).toEqual({ connectionId: null, id: 'brief', profile: 'default' })
})

function SimpleButton({ sessionId }: { sessionId: string }) {
  return <ChatItemsButton chat={useChatOwner(sessionId)} sessionId={sessionId} />
}

it('offers the items in simple mode only, with the count, and fronts Overview on click in Portal', async () => {
  closeOverviewPane()
  setInterfaceMode('simple')
  render(<SimpleButton sessionId="busy" />)

  // The page and the two files; a chat that is not the one on screen has no web links read.
  const button = await screen.findByRole('button', { name: '3 items' })
  expect($overviewOpen.get()).toBe(false)

  await act(async () => fireEvent.click(button))
  expect($overviewOpen.get()).toBe(true)
  expect($chatItemsOpen.get()).toBe(false)

  cleanup()
  closeOverviewPane()
  setInterfaceMode('advanced')
  render(<SimpleButton sessionId="busy" />)
  expect(screen.queryByRole('button', { name: /items/ })).toBeNull()
})

it('offers the items in simple mode when the chat has only its agent’s routines', async () => {
  commitCronJobsRequest(beginCronJobsRequest('\u0000all'), [
    { enabled: true, id: 'brief', name: 'Morning brief', profile: 'default', schedule: { kind: 'interval', minutes: 60 } } as CronJob
  ])
  setInterfaceMode('simple')
  render(<SimpleButton sessionId="quiet" />)

  await waitFor(() => expect(getLibraryItems).toHaveBeenCalled())
  expect(screen.getByRole('button', { name: '1 item' })).toBeTruthy()
})

it('shows another chat from its first frame, never the artifact open in the one before', async () => {
  const frames: Array<[null | string, boolean]> = []

  function Frames() {
    const sessionId = useStore($focusedStoredSessionId)

    useLayoutEffect(() => {
      frames.push([sessionId, Boolean(screen.queryByText('Preview of Status page'))])
    }, [sessionId])

    return null
  }

  setSelectedStoredSessionId('busy')
  render(
    <>
      <ChatItemsPane />
      <Frames />
    </>
  )
  fireEvent.click(await screen.findByRole('button', { name: /Status page/ }))
  expect(screen.getByText('Preview of Status page')).toBeTruthy()

  act(() => setSelectedStoredSessionId('quiet'))
  expect(frames.at(-1)).toEqual(['quiet', false])
  expect(await screen.findByRole('tablist', { name: 'Chat items' })).toBeTruthy()
})

it('reads a chat listed with no profile as the default agent’s, not as a namesake’s', async () => {
  getLibraryItems.mockResolvedValue({ items: [libraryRow('/out/ops.md', { profile: 'ops', session_id: 'twin' })] })
  setSessions([{ ...row('twin', 'Twin'), profile: '' }])
  setSelectedStoredSessionId('twin')
  render(<ChatItemsPane />)

  await waitFor(() => expect(getLibraryItems).toHaveBeenCalled())
  expect(await screen.findByText('Nothing here yet')).toBeTruthy()
  expect(screen.queryByRole('button', { name: /ops\.md/ })).toBeNull()

  // The namesake is in the same list: the chat listed under its own profile shows its file.
  act(() => setSessions([{ ...row('twin', 'Ops twin'), profile: 'ops' }]))
  expect(await screen.findByRole('button', { name: /ops\.md/ })).toBeTruthy()
})
