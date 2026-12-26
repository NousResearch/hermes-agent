// Pinning an ARCHIVED row must restore the session first: an archived row is
// absent from every loaded slice, so its pin write could neither reach the
// backend (session-pin-sync holds PATCHes until the row loads) nor render in
// the Pinned section. The row's Pin verb therefore hands the archive verb the
// row — dispatch-by-state (#98813) restores it — before toggling the pin.
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import type { SessionInfo } from '@/types/hermes'

import { SidebarSessionsSection } from './sessions-section'

const archivedSession = {
  archived: true,
  cwd: null,
  id: 'local-tip-1',
  _lineage_root_id: 'local-root-1',
  last_active: 100,
  message_count: 3,
  model: null,
  profile: 'default',
  started_at: 100,
  title: 'Archived chat',
  unread: false
} as unknown as SessionInfo

function renderSection(overrides?: {
  onArchiveSession?: ReturnType<typeof vi.fn<(sessionId: string, session?: SessionInfo) => void>>
  onTogglePin?: ReturnType<typeof vi.fn<(sessionId: string) => void>>
}) {
  const onArchiveSession = overrides?.onArchiveSession ?? vi.fn<(sessionId: string, session?: SessionInfo) => void>()
  const onTogglePin = overrides?.onTogglePin ?? vi.fn<(sessionId: string) => void>()

  render(
    <SidebarSessionsSection
      activeSessionId={null}
      emptyState={<div>empty</div>}
      label="RESULTS"
      onArchiveSession={onArchiveSession}
      onDeleteSession={vi.fn()}
      onResumeSession={vi.fn()}
      onToggle={() => undefined}
      onTogglePin={onTogglePin}
      onToggleUnread={vi.fn()}
      open
      pinned={false}
      preserveOrder
      sessions={[archivedSession]}
    />
  )

  return { onArchiveSession, onTogglePin }
}

async function chooseMenuVerb(name: 'Pin' | 'Archive') {
  const trigger = screen.getByRole('button', { name: 'Session actions' })
  fireEvent.focus(trigger)
  fireEvent.keyDown(trigger, { key: 'Enter' })

  const item = await screen.findByRole('menuitem', { name })
  fireEvent.click(item)

  await waitFor(() => {
    expect(screen.queryByRole('menu')).toBeNull()
  })
}

describe('archived rows in a sidebar section', () => {
  it('the menu offers Unarchive for an archived row', async () => {
    renderSection()

    const trigger = screen.getByRole('button', { name: 'Session actions' })
    fireEvent.focus(trigger)
    fireEvent.keyDown(trigger, { key: 'Enter' })

    expect(await screen.findByRole('menuitem', { name: 'Unarchive' })).toBeTruthy()
    expect(screen.queryByRole('menuitem', { name: 'Archive' })).toBeNull()
  })

  it('pinning an archived row restores it and pins the durable id', async () => {
    const { onArchiveSession, onTogglePin } = renderSection()

    await chooseMenuVerb('Pin')

    expect(onArchiveSession).toHaveBeenCalledWith('local-tip-1', archivedSession)
    expect(onTogglePin).toHaveBeenCalledWith('local-root-1')
  })
})
