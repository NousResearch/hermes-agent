import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import type { SessionInfo } from '@/hermes'
import { $activeGatewayProfile } from '@/store/profile'
import { $activeSessionId, $selectedStoredSessionId, $sessions } from '@/store/session'
import { $sessionTiles, clearAllSessionStates } from '@/store/session-states'
import { makeCwdSession } from '@/test/session-info'

import { moveRowFocus } from '../row-focus'
import { SimplifiedSessionList } from '../simplified-session-list'

const noop = () => {}

const makeChat = (id: string, overrides: Partial<SessionInfo> = {}): SessionInfo =>
  makeCwdSession('/repo/app', {
    connection_id: 'local',
    id,
    profile: 'default',
    source: 'desktop',
    title: id,
    ...overrides
  })

const makeBranch = (id: string, parentId: string, overrides: Partial<SessionInfo> = {}): SessionInfo =>
  makeChat(id, { _branched_from: parentId, parent_session_id: parentId, ...overrides })

function renderList(
  sessions: SessionInfo[],
  options: {
    activeSessionId?: string | null
    contextSessions?: SessionInfo[]
    searching?: boolean
  } = {}
) {
  return render(
    <MemoryRouter>
      <StableNavigateProvider>
        <RootTooltipProvider>
          <div onKeyDown={moveRowFocus}>
            <SimplifiedSessionList
              activeSessionId={options.activeSessionId ?? null}
              ambiguousIds={new Set()}
              contextSessions={options.contextSessions}
              onArchiveSession={noop}
              onBranchSession={noop}
              onDeleteSession={noop}
              onResumeSession={noop}
              onUpdate={noop}
              pinnedIds={new Set()}
              searching={options.searching}
              sessions={sessions}
            />
          </div>
        </RootTooltipProvider>
      </StableNavigateProvider>
    </MemoryRouter>
  )
}

beforeEach(() => {
  clearAllSessionStates()
  $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
  $activeGatewayProfile.set('default')
  $selectedStoredSessionId.set(null)
  $activeSessionId.set(null)
  $sessions.set([])
  $sessionTiles.set([])
})

afterEach(() => {
  cleanup()
  clearAllSessionStates()
  $apiRequestScope.set({ connectionId: null, profile: null })
})

describe('Portal branched chat sidebar nesting (HADESK-472)', () => {
  it('nests 1 and 2 branches directly under their parent with zero connector elbows', () => {
    const parent1 = makeChat('p1', { last_active: 200, title: 'Design system' })
    const b1 = makeBranch('p1-b1', 'p1', { last_active: 195, title: 'Explore light mode' })

    const parent2 = makeChat('p2', { last_active: 180, title: 'Query planner' })
    const p2b1 = makeBranch('p2-b1', 'p2', { last_active: 175, title: 'Hash join benchmark' })
    const p2b2 = makeBranch('p2-b2', 'p2', { last_active: 170, title: 'Merge join benchmark' })

    const { container } = renderList([parent1, b1, parent2, p2b1, p2b2])

    const clusters = container.querySelectorAll('[data-slot="portal-session-cluster"]')

    expect(clusters).toHaveLength(2)
    expect(clusters[0].querySelectorAll('[data-branch-row="true"]')).toHaveLength(1)
    expect(clusters[1].querySelectorAll('[data-branch-row="true"]')).toHaveLength(2)
    expect(container.querySelector('[data-slot="portal-branch-more-item"]')).toBeNull()
    expect(container.textContent).not.toContain('├─')
    expect(container.textContent).not.toContain('└─')
  })

  it('marks each nested branch with one decorative corner arrow while parents and normal chats stay unmarked (HADESK-585)', () => {
    const parent = makeChat('parent', { last_active: 300, title: 'Plan a long weekend in Lisbon' })
    const branch1 = makeBranch('b1', 'parent', { last_active: 290, title: 'Make day 2 a beach day' })
    const branch2 = makeBranch('b2', 'parent', { last_active: 280, title: 'Add a day trip to Sintra' })
    const normal = makeChat('normal', { last_active: 200, title: 'Unrelated chat' })

    const { container } = renderList([parent, branch1, branch2, normal])

    const branchRows = container.querySelectorAll('[data-branch-row="true"]')

    expect(branchRows).toHaveLength(2)

    for (const row of branchRows) {
      const slots = row.querySelectorAll('[data-slot="branch-arrow"]')

      expect(slots).toHaveLength(1)
      expect(slots[0].getAttribute('aria-hidden')).toBe('true')
      expect(slots[0].querySelector('svg')?.getAttribute('aria-hidden')).toBe('true')
    }

    // The parent row and an ordinary top-level chat carry no marker.
    for (const name of ['Plan a long weekend in Lisbon', 'Unrelated chat']) {
      const button = screen.getByRole('button', { name })

      expect(button.querySelector('[data-slot="branch-arrow"]')).toBeNull()
    }

    // Each branch is announced as a branch of its parent.
    expect(
      screen.getByRole('button', { name: 'Make day 2 a beach day, branch of Plan a long weekend in Lisbon' })
    ).toBeTruthy()
  })

  it('keeps the marker and its branch announcement on a selected branch with a long truncating title', () => {
    const parentTitle = 'Plan a long weekend in Lisbon'
    const longTitle = 'Make day 2 a beach day with a long enough title that it must ellipsize'
    const parent = makeChat('parent', { last_active: 300, title: parentTitle })
    const branch = makeBranch('b1', 'parent', { last_active: 290, title: longTitle })

    const { container } = renderList([parent, branch], { activeSessionId: 'b1' })
    const branchRow = container.querySelector('[data-branch-row="true"]')!
    const arrow = branchRow.querySelector('[data-slot="branch-arrow"]')

    expect(arrow).toBeTruthy()
    expect(arrow?.querySelector('svg')?.getAttribute('aria-hidden')).toBe('true')
    expect(branchRow.querySelector('.portal-session-row')?.getAttribute('aria-current')).toBe('page')

    const button = screen.getByRole('button', { name: `${longTitle}, branch of ${parentTitle}` })

    expect(button.querySelector('[data-slot="session-title"]')?.textContent).toBe(longTitle)
  })

  it('gives "N more branches" no arrow but the same leading slot as the branch titles', () => {
    const parent = makeChat('parent', { last_active: 300, title: 'API rewrite' })
    const branches = ['Branch 1', 'Branch 2', 'Branch 3', 'Branch 4', 'Branch 5'].map((title, i) =>
      makeBranch(`b${i + 1}`, 'parent', { last_active: 290 - i, title })
    )

    const { container } = renderList([parent, ...branches])

    expect(container.querySelectorAll('[data-branch-row="true"]')).toHaveLength(2)
    expect(container.querySelectorAll('[data-slot="branch-arrow"]')).toHaveLength(2)

    const moreBtn = screen.getByRole('button', { name: '3 more branches' })

    expect(moreBtn.querySelector('svg')).toBeNull()
    expect(moreBtn.querySelector('[data-slot="branch-arrow"]')).toBeNull()

    const spacer = moreBtn.querySelector('[data-slot="branch-more-spacer"]')

    expect(spacer).toBeTruthy()
    expect(spacer).toBe(moreBtn.firstElementChild)
    expect(spacer?.getAttribute('aria-hidden')).toBe('true')

    // Expanding shows all five branches, each with its arrow, and retires the overflow row.
    fireEvent.click(moreBtn)

    expect(container.querySelectorAll('[data-branch-row="true"]')).toHaveLength(5)
    expect(container.querySelectorAll('[data-slot="branch-arrow"]')).toHaveLength(5)
    expect(screen.queryByRole('button', { name: /more branch/i })).toBeNull()
  })

  it('shows 2 of 5 branches initially, expands remaining 3 in place, and always keeps an active branch visible', () => {
    const parent = makeChat('parent', { last_active: 300, title: 'API rewrite' })
    const branches = ['Branch 1', 'Branch 2', 'Branch 3', 'Branch 4', 'Branch 5'].map((title, i) =>
      makeBranch(`b${i + 1}`, 'parent', { last_active: 290 - i, title })
    )

    const { container, rerender } = renderList([parent, ...branches])

    expect(container.querySelectorAll('[data-branch-row="true"]')).toHaveLength(2)
    const moreBtn = screen.getByRole('button', { name: '3 more branches' })

    expect(moreBtn.querySelector('time')).toBeNull()
    expect(moreBtn.querySelector('svg')).toBeNull()

    // Selecting a hidden 4th branch keeps it visible immediately while still collapsing the rest.
    rerender(
      <MemoryRouter>
        <StableNavigateProvider>
          <RootTooltipProvider>
            <div onKeyDown={moveRowFocus}>
              <SimplifiedSessionList
                activeSessionId="b4"
                ambiguousIds={new Set()}
                onArchiveSession={noop}
                onBranchSession={noop}
                onDeleteSession={noop}
                onResumeSession={noop}
                onUpdate={noop}
                pinnedIds={new Set()}
                sessions={[parent, ...branches]}
              />
            </div>
          </RootTooltipProvider>
        </StableNavigateProvider>
      </MemoryRouter>
    )

    expect(container.querySelectorAll('[data-branch-row="true"]')).toHaveLength(3)
    expect(screen.getByRole('button', { name: 'Branch 4, branch of API rewrite' })).toBeTruthy()
    const updatedMoreBtn = screen.getByRole('button', { name: '2 more branches' })

    // Activating the overflow button expands all 5 branches in place.
    fireEvent.click(updatedMoreBtn)
    expect(container.querySelectorAll('[data-branch-row="true"]')).toHaveLength(5)
    expect(screen.queryByRole('button', { name: /more branch/i })).toBeNull()
  })

  it('never renders or nests delegated subagent chats as user branches', () => {
    const parent = makeChat('parent', { last_active: 200, title: 'Main task' })
    const userBranch = makeBranch('b1', 'parent', { last_active: 190, title: 'Alternative approach' })
    const subagent = makeChat('sub1', {
      last_active: 195,
      parent_session_id: 'parent',
      source: 'subagent',
      title: 'Subagent: grep'
    })
    const internalChild = makeChat('sub2', {
      is_internal_child: true,
      last_active: 192,
      parent_session_id: 'parent',
      title: 'Subagent: tests'
    })

    const { container } = renderList([parent, userBranch, subagent, internalChild])

    expect(container.querySelectorAll('[data-branch-row="true"]')).toHaveLength(1)
    expect(screen.getByRole('button', { name: 'Alternative approach, branch of Main task' })).toBeTruthy()
    expect(screen.queryByText(/Subagent:/)).toBeNull()
  })

  it('names a branch by its first new user message unless explicitly renamed', () => {
    const parent = makeChat('parent', { last_active: 200, preview: 'Build auth flow', title: 'Auth flow' })
    const derived = makeBranch('b1', 'parent', {
      first_branch_message: 'Switch login to passkeys',
      last_active: 195,
      preview: 'Build auth flow',
      title: 'Auth flow #2',
      title_source: 'derived'
    })
    const renamed = makeBranch('b2', 'parent', {
      first_branch_message: 'Use OAuth2 PKCE',
      last_active: 190,
      title: 'OAuth spike',
      title_source: 'user'
    })

    renderList([parent, derived, renamed])

    expect(screen.getByRole('button', { name: 'Switch login to passkeys, branch of Auth flow' })).toBeTruthy()
    expect(screen.getByRole('button', { name: 'OAuth spike, branch of Auth flow' })).toBeTruthy()
  })

  it('shows parent context above a branch that matched sidebar search', () => {
    const parent = makeChat('parent', { last_active: 200, title: 'Database architecture' })
    const branch = makeBranch('b1', 'parent', { last_active: 190, title: 'Compare DuckDB vs SQLite' })

    const { container } = renderList([branch], {
      contextSessions: [parent, branch],
      searching: true
    })

    const cluster = container.querySelector('[data-slot="portal-session-cluster"]')!

    expect(cluster).toBeTruthy()
    expect(cluster.querySelector('[data-search-context-parent="true"]')).toBeTruthy()
    expect(within(cluster as HTMLElement).getByRole('button', { name: 'Database architecture' })).toBeTruthy()
    expect(
      within(cluster as HTMLElement).getByRole('button', {
        name: 'Compare DuckDB vs SQLite, branch of Database architecture'
      })
    ).toBeTruthy()
  })

  it('traverses parent -> visible branches -> overflow row -> next top-level chat via Arrow keys', () => {
    const parent = makeChat('parent', { last_active: 300, title: 'Parent chat' })
    const branches = ['Branch A', 'Branch B', 'Branch C', 'Branch D'].map((title, i) =>
      makeBranch(`b${i}`, 'parent', { last_active: 290 - i, title })
    )
    const nextChat = makeChat('next', { last_active: 100, title: 'Next top-level chat' })

    renderList([parent, ...branches, nextChat])

    const parentBtn = screen.getByRole('button', { name: 'Parent chat' })
    const branchABtn = screen.getByRole('button', { name: 'Branch A, branch of Parent chat' })
    const branchBBtn = screen.getByRole('button', { name: 'Branch B, branch of Parent chat' })
    const moreBtn = screen.getByRole('button', { name: '2 more branches' })
    const nextBtn = screen.getByRole('button', { name: 'Next top-level chat' })

    const doc = parentBtn.ownerDocument

    parentBtn.focus()
    expect(doc.activeElement).toBe(parentBtn)

    fireEvent.keyDown(parentBtn, { key: 'ArrowDown' })
    expect(doc.activeElement).toBe(branchABtn)

    fireEvent.keyDown(branchABtn, { key: 'ArrowDown' })
    expect(doc.activeElement).toBe(branchBBtn)

    fireEvent.keyDown(branchBBtn, { key: 'ArrowDown' })
    expect(doc.activeElement).toBe(moreBtn)

    fireEvent.keyDown(moreBtn, { key: 'ArrowDown' })
    expect(doc.activeElement).toBe(nextBtn)

    fireEvent.keyDown(nextBtn, { key: 'ArrowUp' })
    expect(doc.activeElement).toBe(moreBtn)
  })

  it('defines exact Figma 3159:10891 / 3159:10935 pure-indentation pill tokens and CSS rules', () => {
    const tokensCss = readFileSync(resolve(__dirname, '../../../redesign/tokens/sidebar.css'), 'utf8')
    const sidebarCss = readFileSync(resolve(__dirname, './portal-sidebar.css'), 'utf8')

    expect(tokensCss).toContain('--portal-sidebar-branch-indent: 1.5rem;')
    expect(tokensCss).toContain('--portal-sidebar-branch-row: 2rem;')
    expect(tokensCss).toContain('--portal-sidebar-branch-gap: 0.25rem;')
    expect(tokensCss).toContain('--portal-sidebar-branch-pad: 0.625rem;')
    expect(sidebarCss).toContain('padding-inline-start: var(--portal-sidebar-branch-indent);')
    expect(sidebarCss).toContain('border-radius: var(--portal-sidebar-chat-radius);')
    expect(sidebarCss).toContain('.portal-branch-more')
  })
})
