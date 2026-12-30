// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PaneVisibleContext } from '@/components/pane-shell/pane-visibility'

import type { PreviewSignInEvent } from '../../../../electron/preview-guest-sign-in'

import { PreviewSignIn } from './preview-sign-in'

const desktopWindow = window as unknown as { hermesDesktop?: Window['hermesDesktop'] }
const initial = desktopWindow.hermesDesktop
const answer = vi.fn(async () => undefined)
let emit!: (event: PreviewSignInEvent) => void

beforeEach(() => {
  answer.mockClear()
  desktopWindow.hermesDesktop = {
    answerPreviewSignIn: answer,
    onPreviewSignIn: (callback: typeof emit) => {
      emit = callback

      return () => undefined
    }
  } as unknown as Window['hermesDesktop']
})

afterEach(() => {
  cleanup()
  desktopWindow.hermesDesktop = initial
})

function openTab(visible = true) {
  render(
    <PaneVisibleContext value={visible}>
      <PreviewSignIn webviewRef={{ current: { getWebContentsId: () => 7 } }} />
    </PaneVisibleContext>
  )
}

const ask = (webContentsId: number, retry = false) =>
  act(async () => emit({ request: { id: 3, origin: 'https://staging.test:8443', retry }, webContentsId }))

describe('PreviewSignIn', () => {
  it("shows the site's origin and sends what the user typed", async () => {
    openTab()
    await ask(7, true)

    expect(screen.getByRole('dialog').textContent).toContain('https://staging.test:8443')
    expect(screen.getByText(/did not accept/)).toBeTruthy()

    const password = screen.getByLabelText('Password') as HTMLInputElement
    expect(password.type).toBe('password')
    fireEvent.change(screen.getByLabelText('User name'), { target: { value: 'me' } })
    fireEvent.change(password, { target: { value: 's3cret' } })
    fireEvent.click(screen.getByRole('button', { name: 'Sign in' }))

    expect(answer).toHaveBeenCalledExactlyOnceWith(7, 3, { password: 's3cret', username: 'me' })
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('leaves another tab alone, refuses while hidden, and closes when the page stops asking', async () => {
    openTab()
    await ask(8)
    expect(screen.queryByRole('dialog')).toBeNull()

    await ask(7)
    expect(screen.queryByRole('dialog')).not.toBeNull()
    await act(async () => emit({ request: null, webContentsId: 7 }))
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(answer).not.toHaveBeenCalled()

    cleanup()
    openTab(false)
    await ask(7)
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(answer).toHaveBeenCalledExactlyOnceWith(7, 3, null)
  })
})
