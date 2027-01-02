import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import type { ComponentProps } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { setInterfaceMode } from '@/store/interface-mode'
import { $activeGatewayProfile } from '@/store/profile'
import { $sessions } from '@/store/session'
import { makeCwdSession } from '@/test/session-info'
import type { SessionInfo } from '@/types/hermes'

import { SimplifiedSessionList } from './simplified-session-list'

// HADESK-467: a redesign chat's … menu opens beside its button, so it never covers the chats below.

const noop = () => {}

type OnUpdate = ComponentProps<typeof SimplifiedSessionList>['onUpdate']

function mountTrigger(dir: 'ltr' | 'rtl' = 'ltr', extra: Partial<SessionInfo> = {}, onUpdate: OnUpdate = noop) {
  const session = makeCwdSession('/www/app', {
    connection_id: 'local',
    id: 'beside',
    profile: 'default',
    title: 'Beside',
    ...extra
  })

  $sessions.set([session])

  const { container } = render(
    <MemoryRouter>
      <StableNavigateProvider>
        <RootTooltipProvider>
          <div dir={dir}>
            <SimplifiedSessionList
              activeSessionId={null}
              ambiguousIds={new Set()}
              onArchiveSession={noop}
              onBranchSession={noop}
              onDeleteSession={noop}
              onResumeSession={noop}
              onUpdate={onUpdate}
              pinnedIds={new Set()}
              sessions={[session]}
            />
          </div>
        </RootTooltipProvider>
      </StableNavigateProvider>
    </MemoryRouter>
  )

  return container.querySelector<HTMLElement>('.portal-row-action')!
}

function openRowMenu(trigger: HTMLElement, by: 'keyboard' | 'pointer') {
  if (by === 'pointer') {
    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
  } else {
    fireEvent.keyDown(trigger, { key: 'Enter' })
  }

  const menu = screen.getByRole('menu')

  return [menu.getAttribute('data-side'), menu.getAttribute('data-align')]
}

beforeEach(() => {
  setInterfaceMode('simple')
  $apiRequestScope.set({ connectionId: 'local', profile: 'default' })
  $activeGatewayProfile.set('default')
})

afterEach(() => {
  cleanup()
  $sessions.set([])
  $apiRequestScope.set({ connectionId: null, profile: null })
})

describe("a chat's … menu", () => {
  // Pinned never lists archived chats, so the pinned set the row is handed cannot name this one (#169899).
  it('offers Unpin on a chat that is both archived and pinned', () => {
    const onUpdate = vi.fn<OnUpdate>()

    openRowMenu(mountTrigger('ltr', { archived: true, pinned: true }, onUpdate), 'pointer')
    fireEvent.click(screen.getByRole('menuitem', { name: 'Unpin' }))

    expect(onUpdate).toHaveBeenCalledWith(expect.objectContaining({ id: 'beside' }), 'pinned', false)
  })

  it.each(['pointer', 'keyboard'] as const)('opens to the right, top-aligned, from the %s', by => {
    expect(openRowMenu(mountTrigger(), by)).toEqual(['right', 'start'])
  })

  it('drops below, end-aligned, when the window has no room to the right', () => {
    const trigger = mountTrigger()

    Object.defineProperty(trigger, 'getBoundingClientRect', {
      configurable: true,
      value: () =>
        ({ bottom: 40, height: 28, left: 0, right: window.innerWidth - 40, top: 12, width: 28, x: 0, y: 12 }) as DOMRect
    })

    expect(openRowMenu(trigger, 'pointer')).toEqual(['bottom', 'end'])
  })

  describe('under dir=rtl, where the sidebar sits on the right edge', () => {
    function placeTrigger(trigger: HTMLElement, left: number) {
      Object.defineProperty(trigger, 'getBoundingClientRect', {
        configurable: true,
        value: () => ({ bottom: 40, height: 28, left, right: left + 28, top: 12, width: 28, x: left, y: 12 }) as DOMRect
      })
    }

    it('opens to the left, into the canvas, top-aligned', () => {
      const trigger = mountTrigger('rtl')

      placeTrigger(trigger, window.innerWidth - 60)

      expect(openRowMenu(trigger, 'pointer')).toEqual(['left', 'start'])
    })

    it('drops below, end-aligned, when the window has no room to the left', () => {
      const trigger = mountTrigger('rtl')

      placeTrigger(trigger, 40)

      expect(openRowMenu(trigger, 'keyboard')).toEqual(['bottom', 'end'])
    })
  })
})
