import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import type { ReactElement } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { RemoteSetupFields } from './fields'
import { type RemoteSetupHost, useRemoteSetup } from './use-remote-setup'

function Harness({ host }: { host: RemoteSetupHost }): ReactElement {
  const setup = useRemoteSetup({ host })

  return (
    <>
      <button
        onClick={() =>
          setup.reset({
            authMode: 'proxy',
            oauthConnected: true,
            url: 'https://proxy.example'
          })
        }
        type="button"
      >
        Load saved proxy
      </button>
      <button disabled={!setup.canTest || setup.testing} onClick={() => void setup.test()} type="button">
        Test connection
      </button>
      <output data-testid="can-commit">{setup.canCommit ? 'yes' : 'no'}</output>
      <RemoteSetupFields setup={setup} />
    </>
  )
}

afterEach(() => {
  cleanup()
  Reflect.deleteProperty(window, 'hermesDesktop')
})

describe('RemoteSetupFields auth selector', () => {
  it('stays visible after a failed-probe mode pick', async () => {
    const probeConnectionConfig = vi.fn().mockRejectedValue(new Error('redirected'))
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { probeConnectionConfig } })

    render(<Harness host="first-run" />)
    fireEvent.change(screen.getByLabelText('Gateway URL'), { target: { value: 'https://proxy.example' } })
    await act(async (): Promise<void> => {
      await new Promise(resolve => setTimeout(resolve, 550))
    })

    expect(screen.getByRole('button', { name: 'Session token' })).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Auth proxy' })).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Session token' }))
    expect(screen.getByRole('button', { name: 'Session token' })).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Auth proxy' })).toBeTruthy()
    expect(screen.getByPlaceholderText('Paste session token')).toBeTruthy()

    await act(async (): Promise<void> => {
      await new Promise(resolve => setTimeout(resolve, 550))
    })
    expect(probeConnectionConfig).toHaveBeenCalledTimes(1)
  })

  it.each<RemoteSetupHost>(['settings', 'first-run'])(
    'shows the selector for a saved proxy connection and switches to token in %s',
    async (host: RemoteSetupHost): Promise<void> => {
      const probeConnectionConfig = vi.fn()
      const testConnectionConfig = vi.fn().mockResolvedValue({
        baseUrl: 'https://proxy.example',
        ok: true,
        version: null
      })
      Object.defineProperty(window, 'hermesDesktop', {
        configurable: true,
        value: { probeConnectionConfig, testConnectionConfig }
      })

      render(<Harness host={host} />)
      fireEvent.click(screen.getByRole('button', { name: 'Load saved proxy' }))

      expect(screen.getByRole('button', { name: 'Auth proxy' })).toBeTruthy()
      expect(screen.getByRole('button', { name: 'Session token' })).toBeTruthy()

      fireEvent.click(screen.getByRole('button', { name: 'Session token' }))
      expect(screen.getByRole('button', { name: 'Auth proxy' })).toBeTruthy()
      fireEvent.change(screen.getByPlaceholderText('Paste session token'), { target: { value: 'proxy-token' } })

      await act(async (): Promise<void> => {
        await new Promise(resolve => setTimeout(resolve, 550))
      })
      expect(probeConnectionConfig).not.toHaveBeenCalled()

      if (host === 'settings') {
        expect(screen.getByTestId('can-commit').textContent).toBe('yes')
      } else {
        expect(screen.getByTestId('can-commit').textContent).toBe('no')
        fireEvent.click(screen.getByRole('button', { name: 'Test connection' }))
        await waitFor(() => expect(screen.getByTestId('can-commit').textContent).toBe('yes'))
        expect(testConnectionConfig).toHaveBeenCalledWith({
          mode: 'remote',
          remoteAuthMode: 'token',
          remoteToken: 'proxy-token',
          remoteUrl: 'https://proxy.example'
        })
      }
    }
  )
})
