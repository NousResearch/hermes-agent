// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { getExactSessionTranscript, getLearningNode, type LearningNodeDetail } from '@/hermes'

import { openSession } from '../open-session'

import { NodeContextMenu, type NodeMenuTarget } from './node-context-menu'

const scope = vi.hoisted(() => ({ connectionId: 'conn-a' as null | string, profile: 'p1' as null | string }))
const profileSwitch = vi.hoisted(() => ({ fire: () => {} }))

vi.mock('@/app/learning/archive-skill-confirm-dialog', () => ({
  ArchiveSkillConfirmDialog: () => null,
  fireOptimistic: vi.fn()
}))
vi.mock('@/components/chat/code-editor', () => ({ CodeEditor: () => null }))
vi.mock('@/hermes', () => ({
  deleteLearningNode: vi.fn(),
  editLearningNode: vi.fn(),
  ExactTranscriptUnsupportedError: class extends Error {},
  getApiRequestConnection: () => scope.connectionId,
  getApiRequestProfile: () => scope.profile,
  getExactSessionTranscript: vi.fn(),
  getLearningNode: vi.fn()
}))
vi.mock('@/store/notifications', () => ({ notifyError: vi.fn() }))
vi.mock('@/store/starmap', () => ({ evictStarmapNode: vi.fn(), loadStarmapGraph: vi.fn() }))
vi.mock('../hooks/use-on-profile-switch', () => ({
  useOnProfileSwitch: (onSwitch: () => void) => {
    profileSwitch.fire = onSwitch
  }
}))
vi.mock('../open-session', () => ({ openSession: vi.fn() }))

const target: NodeMenuTarget = { id: 'memory:memory:0:abc', kind: 'memory', label: 'Office is in Porto', x: 10, y: 10 }
const owner = { connectionId: 'conn-a', profile: 'p1' }

function detail(source: LearningNodeDetail['source']): LearningNodeDetail {
  return { content: 'Office is in Porto', kind: 'memory', label: 'Office is in Porto', ok: true, source }
}

const recorded = detail({
  attributed: true,
  history: [{ origin: 'assistant_tool', sources: [{ available: false, kind: 'chat', reason: 'deleted', session_id: 'chat-b' }] }],
  origin: 'assistant_tool',
  sources: [
    { available: true, kind: 'chat', session_id: 'chat-a', title: 'Office move' },
    { available: false, kind: 'file', path: '/work/lease.txt', reason: 'missing' },
    { available: false, kind: 'file', path: '/workspace/plan.txt', reason: 'remote' }
  ]
})

async function openSources() {
  render(
    <MemoryRouter>
      <NodeContextMenu onClose={vi.fn()} onNodeRemoved={vi.fn()} target={target} />
    </MemoryRouter>
  )
  fireEvent.keyDown(await screen.findByRole('menuitem', { name: 'Where this came from…' }), { key: 'Enter' })
  await screen.findByText('Where this memory came from')
}

beforeEach(() => {
  Object.assign(scope, owner)
})

afterEach(() => {
  cleanup()
  vi.mocked(getLearningNode).mockReset()
  vi.mocked(getExactSessionTranscript).mockReset()
  vi.mocked(openSession).mockReset()
})

describe('Where this came from', () => {
  it('lists each recorded source; a file is named, never opened on this machine', async () => {
    vi.mocked(getLearningNode).mockResolvedValue(recorded)

    await openSources()

    const [current, earlier] = screen.getAllByRole('button', { name: 'View chat' }) as HTMLButtonElement[]
    expect(current.disabled).toBe(false)
    expect(earlier.disabled).toBe(true)
    expect(screen.getByText('lease.txt').title).toBe('/work/lease.txt')
    expect(screen.queryByRole('button', { name: 'Show in folder' })).toBeNull()
    expect(screen.getByText('Unavailable: the file is gone')).toBeTruthy()
    expect(screen.getByText('Remote file: availability not checked')).toBeTruthy()
    expect(screen.getByText('Unavailable: the chat was deleted')).toBeTruthy()
  })

  it('gives every grid between a source row and the dialog a shrinkable column, so a long name cannot push View chat out', async () => {
    vi.mocked(getLearningNode).mockResolvedValue(recorded)

    await openSources()

    // jsdom has no layout: assert the track rule the rig measures. An implicit `auto` track sizes
    // to an unbreakable file name and widens every nested grid past the dialog.
    const [viewChat] = screen.getAllByRole('button', { name: 'View chat' })
    const dialog = screen.getByRole('dialog')
    const grids: string[] = []

    for (let el = viewChat.parentElement; el && el !== dialog; el = el.parentElement) {
      if (el.classList.contains('grid')) {
        grids.push(el.className)
      }
    }

    expect(grids.length).toBeGreaterThanOrEqual(4)
    grids.forEach(className => expect(className).toContain('grid-cols-[minmax(0,1fr)]'))
  })

  it('re-checks on click and shows that exact chat read-only from the pinned owner, never resuming it', async () => {
    vi.mocked(getLearningNode).mockResolvedValue(recorded)
    vi.mocked(getExactSessionTranscript).mockResolvedValue([
      { content: 'We moved the office to Porto', role: 'user' },
      { content: 'Saved that.', role: 'assistant' }
    ])

    await openSources()
    fireEvent.click(screen.getAllByRole('button', { name: 'View chat' })[0])

    expect(await screen.findByText('We moved the office to Porto')).toBeTruthy()
    expect(vi.mocked(getLearningNode)).toHaveBeenLastCalledWith(target.id, owner)
    expect(vi.mocked(getLearningNode)).toHaveBeenCalledTimes(2)
    expect(vi.mocked(getExactSessionTranscript)).toHaveBeenCalledWith('chat-a', owner)
    expect(vi.mocked(openSession)).not.toHaveBeenCalled()
  })

  it('shows the chat as the transcript does: hidden rows skipped, display text and Responses replies used', async () => {
    vi.mocked(getLearningNode).mockResolvedValue(recorded)
    vi.mocked(getExactSessionTranscript).mockResolvedValue([
      { content: 'MODEL ONLY HEARTBEAT', display_kind: 'hidden', role: 'user', row_id: 1 },
      { content: 'MODEL ONLY SKILL BODY', display_content: '/remember the office', role: 'user', row_id: 2 },
      {
        codex_message_items: [{ content: [{ text: 'Saved Porto.', type: 'output_text' }], role: 'assistant', type: 'message' }],
        content: '',
        role: 'assistant',
        row_id: 3
      }
    ] as never)

    await openSources()
    fireEvent.click(screen.getAllByRole('button', { name: 'View chat' })[0])

    expect(await screen.findByText('/remember the office')).toBeTruthy()
    expect(screen.getByText('Saved Porto.')).toBeTruthy()
    expect(screen.queryByText(/MODEL ONLY/)).toBeNull()
  })

  it('refuses a chat deleted since the list was read', async () => {
    vi.mocked(getLearningNode).mockResolvedValueOnce(recorded).mockResolvedValueOnce(
      detail({
        attributed: true,
        history: [],
        origin: 'assistant_tool',
        sources: [{ available: false, kind: 'chat', reason: 'deleted', session_id: 'chat-a' }]
      })
    )

    await openSources()
    fireEvent.click(screen.getAllByRole('button', { name: 'View chat' })[0])

    expect(await screen.findByText('This chat is no longer available.')).toBeTruthy()
    expect(vi.mocked(getExactSessionTranscript)).not.toHaveBeenCalled()
  })

  it('drops an in-flight chat read when the window switches to another profile', async () => {
    let finish: (messages: { content: string; role: 'user' }[]) => void = () => {}
    vi.mocked(getLearningNode).mockResolvedValue(recorded)
    vi.mocked(getExactSessionTranscript).mockReturnValue(new Promise(resolve => (finish = resolve)))

    await openSources()
    fireEvent.click(screen.getAllByRole('button', { name: 'View chat' })[0])
    await waitFor(() => expect(vi.mocked(getExactSessionTranscript)).toHaveBeenCalled())

    act(() => {
      scope.profile = 'p2'
      profileSwitch.fire()
    })
    await act(async () => finish([{ content: 'Old profile chat', role: 'user' }]))

    await waitFor(() => expect(screen.queryByText('Where this memory came from')).toBeNull())
    expect(screen.queryByText('Old profile chat')).toBeNull()
  })

  it('closes instead of reading when the window now talks to another backend', async () => {
    vi.mocked(getLearningNode).mockResolvedValue(recorded)

    await openSources()
    scope.connectionId = 'conn-b'
    fireEvent.click(screen.getAllByRole('button', { name: 'View chat' })[0])

    await waitFor(() => expect(screen.queryByText('Where this memory came from')).toBeNull())
    expect(vi.mocked(getLearningNode)).toHaveBeenCalledTimes(1)
    expect(vi.mocked(getExactSessionTranscript)).not.toHaveBeenCalled()
  })

  it('says a memory with no record has no source instead of guessing one', async () => {
    vi.mocked(getLearningNode).mockResolvedValue(detail({ attributed: false }))

    await openSources()

    expect(screen.getByText(/No source was recorded for this memory/)).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'View chat' })).toBeNull()
  })
})
