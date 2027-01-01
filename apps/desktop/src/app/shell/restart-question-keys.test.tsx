import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { restartFromChat } from '@/app/chat/composer/typed-restart'
import { ConfirmHost } from '@/components/confirm-host'
import { ConfirmDialog } from '@/components/ui/confirm-dialog'
import type * as HermesApi from '@/hermes'
import { $confirmRequest, confirm } from '@/store/confirm'
import { $shellChoice } from '@/store/shell-variant'

import { GatewayMenuPanel } from './gateway-menu-panel'

const { getStatus, restartGateway } = vi.hoisted(() => ({
  getStatus: vi.fn(async (): Promise<Record<string, unknown>> => ({})),
  restartGateway: vi.fn(async () => ({ name: 'gateway-restart', ok: true, pid: 1 }))
}))

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof HermesApi>()),
  getActionStatus: async () => ({ exit_code: 0, lines: [], name: 'gateway-restart', pid: 1, running: false }),
  getLogs: async () => ({ lines: [] }),
  getStatus,
  restartGateway
}))

afterEach(() => {
  cleanup()
  $confirmRequest.set(null)
  $shellChoice.set(null)
  restartGateway.mockClear()
  getStatus.mockReset().mockResolvedValue({})
})

const focused = () => window.document.activeElement as HTMLElement

/** A key as the browser plays it: the focused button is pressed unless the dialog took the key. */
const press = async (key: string) =>
  act(async () => {
    const at = focused()

    if (fireEvent.keyDown(at, { key }) && at.tagName === 'BUTTON') {
      fireEvent.click(at)
    }
  })

const typed = async () => {
  await act(async () => void restartFromChat({ sessionId: null, storedSessionId: null }))
}

const fromMenu = async () => {
  render(
    <GatewayMenuPanel
      gatewayState="open"
      inferenceStatus={null}
      onClose={vi.fn()}
      onOpenSystem={vi.fn()}
      statusSnapshot={null}
    />
  )
  await act(async () => void fireEvent.click(screen.getByRole('button', { name: /^Restart/ })))
}

// #172261: with Cancel focused, Enter and Space restarted in the classic layout.
describe.each([
  ['classic', false],
  ['redesign', true]
])('the restart question in %s', (_layout, redesign) => {
  describe.each([
    ['typed', typed],
    ['menu', fromMenu]
  ])('%s', (_from, ask) => {
    it.each(['Enter', ' '])('opens on Cancel, where %j restarts nothing', async key => {
      for (const shared of [undefined, ['default', 'workbot']]) {
        $shellChoice.set(redesign)
        getStatus.mockResolvedValue(shared ? { gateway_shared_with: shared } : {})
        render(<ConfirmHost />)
        await ask()

        await waitFor(() => expect(focused().textContent).toBe('Cancel'))
        await press(key)
        expect($confirmRequest.get()).toBeNull()
        expect(restartGateway).not.toHaveBeenCalled()
        cleanup()
      }
    })

    it('restarts once the restart button itself is pressed', async () => {
      $shellChoice.set(redesign)
      render(<ConfirmHost />)
      await ask()
      await waitFor(() => expect(focused().textContent).toBe('Cancel'))
      const dialog = screen.getByRole('dialog')
      const yes = [...dialog.querySelectorAll('button')].find(button => /^Restart/.test(button.textContent ?? ''))!
      act(() => yes.focus())
      await press('Enter')
      await waitFor(() => expect(restartGateway).toHaveBeenCalledOnce())
    })
  })
})

describe('another question of the shared dialog in classic', () => {
  const other = vi.fn()

  const ask = async (third = false) => {
    other.mockClear()
    $shellChoice.set(false)
    render(<ConfirmHost />)
    let answer: boolean | undefined
    const secondaryAction = third ? { label: 'Remove from sidebar', onClick: other } : undefined
    await act(
      async () => void confirm({ destructive: true, secondaryAction, title: 'Delete it?' }).then(ok => (answer = ok))
    )
    await waitFor(() => expect(focused().textContent).toBe('Confirm'))

    return () => answer
  }

  // The focused button decides, never the question's yes.
  it.each(
    ['Enter', ' '].flatMap(key => [
      { button: 'Cancel', key, third: false },
      { button: 'Close', key, third: false },
      { button: 'Cancel', key, third: true },
      { button: 'Close', key, third: true },
      { button: 'Remove from sidebar', key, third: true }
    ])
  )('"$key" on $button (third button: $third) presses that button', async ({ button, key, third }) => {
    const answer = await ask(third)
    act(() => screen.getByRole('button', { name: button }).focus())
    await press(key)
    expect(answer()).toBe(false)
    expect(other).toHaveBeenCalledTimes(button === 'Remove from sidebar' ? 1 : 0)
  })

  it('Enter still confirms with the focus on the dialog itself', async () => {
    const answer = await ask(true)
    act(() => screen.getByRole('dialog').focus())
    expect(focused()).toBe(screen.getByRole('dialog'))
    await press('Enter')
    expect(answer()).toBe(true)
    expect(other).not.toHaveBeenCalled()
  })

  it('Enter in a text field a plugin put in the dialog still confirms', async () => {
    $shellChoice.set(false)
    const onConfirm = vi.fn()
    render(
      <ConfirmDialog onClose={vi.fn()} onConfirm={onConfirm} open title="Rename it?">
        <input aria-label="Name" />
      </ConfirmDialog>
    )
    act(() => screen.getByRole('textbox').focus())
    await press('Enter')
    expect(onConfirm).toHaveBeenCalledOnce()
  })
})
