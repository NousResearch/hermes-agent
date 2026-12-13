import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import * as sessionsApi from '@/api/sessions'
import { ActionsMenu } from '@/components/ui/actions-menu'
import { Button } from '@/components/ui/button'
import { $sessions } from '@/store/session'
import { makeSessionInfo } from '@/test/session-info'

import { SessionRowControls } from './session-row-controls'

// JSDOM cannot measure native hit rectangles. These assertions exercise the
// containment contract and both real controls; native pointer acceptance is
// separately owned by the Desktop reviewer.
afterEach(() => {
  cleanup()
  $sessions.set([])
  vi.restoreAllMocks()
})

it.each([320, 144])('keeps separate contained action slots and a working menu in a %ipx row', async width => {
  const menuAction = vi.fn()
  const row = makeSessionInfo({ id: 'pointer-controls', is_active: false, message_count: 4 })
  $sessions.set([row])
  vi.spyOn(sessionsApi, 'mutateSessionHttp').mockResolvedValue({ ok: true })
  const { container } = render(
    <div style={{ width }}>
      <SessionRowControls row={row}>
        <ActionsMenu
          ariaLabel="Session actions"
          items={kit => <kit.Item onSelect={menuAction}>Keep menu action</kit.Item>}
        >
          <Button aria-label="Session actions" className="relative inset-auto size-7" size="icon-compact">
            Menu
          </Button>
        </ActionsMenu>
      </SessionRowControls>
    </div>
  )
  const cluster = container.querySelector<HTMLElement>('[data-session-row-controls]')!
  expect(getComputedStyle(cluster).gridTemplateColumns).toBe('repeat(2, 1.75rem)')
  expect(getComputedStyle(cluster).width).toBe('3.75rem')
  const settle = screen.getByRole('button', { name: 'Settle' })
  const menu = screen.getByRole('button', { name: 'Session actions' })
  expect(settle.parentElement).not.toBe(menu.parentElement)
  for (const button of [settle, menu]) {
    const slot = button.closest<HTMLElement>('[data-session-control-slot]')!
    const style = getComputedStyle(slot)
    expect(style.position).toBe('relative')
    expect(style.contain).toBe('paint')
    expect(style.overflow).toBe('hidden')
    expect(style.width).toBe('1.75rem')
  }
  await act(async () => fireEvent.click(settle))
  expect(sessionsApi.mutateSessionHttp).toHaveBeenCalledTimes(1)
  fireEvent.pointerDown(menu, { button: 0, ctrlKey: false, pointerType: 'mouse' })
  await waitFor(() => expect(screen.getByRole('menuitem', { name: 'Keep menu action' })).toBeTruthy())
  expect(container.querySelector('[role=menuitem]')).toBeNull()
  fireEvent.click(screen.getByRole('menuitem', { name: 'Keep menu action' }))
  expect(menuAction).toHaveBeenCalledTimes(1)
})
