import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'
import { $confirmRequest } from '@/store/confirm'
import { setInterfaceMode } from '@/store/interface-mode'

const mocks = vi.hoisted(() => ({
  notifyError: vi.fn(),
  reconnectGateway: vi.fn<() => Promise<void>>(),
  restart: vi.fn()
}))

vi.mock('@/store/gateway-reconnect', () => ({
  reconnectGateway: mocks.reconnectGateway
}))

vi.mock('@/store/notifications', () => ({
  notifyError: mocks.notifyError
}))

vi.mock('@/store/system-actions', () => ({
  runGatewayRestart: mocks.restart
}))

import { PortalGatewayMenuPanel as GatewayMenuPanel } from './portal-gateway-menu-panel'

const copy = en.shell.gatewayMenu

const renderPanel = (overrides: Partial<Parameters<typeof GatewayMenuPanel>[0]> = {}) =>
  render(
    <GatewayMenuPanel
      gatewayState="open"
      inferenceStatus={null}
      name="Hermes host"
      onClose={vi.fn()}
      onOpenSystem={vi.fn()}
      {...overrides}
    />
  )

beforeEach(() => {
  mocks.reconnectGateway.mockReset().mockResolvedValue(undefined)
  mocks.notifyError.mockReset()
  mocks.restart.mockReset()
  setInterfaceMode('advanced')
})

afterEach(() => {
  cleanup()
  $confirmRequest.set(null)
  setInterfaceMode('advanced')
})

describe('GatewayMenuPanel reconnect action', () => {
  it('calls reconnect once and disables the row while it is in flight', async () => {
    const { promise, resolve } = Promise.withResolvers<void>()
    mocks.reconnectGateway.mockImplementation(() => promise)

    renderPanel()

    const reconnect = screen.getByRole('button', { name: copy.reconnectDevice })
    fireEvent.click(reconnect)
    fireEvent.click(reconnect)

    expect(mocks.reconnectGateway).toHaveBeenCalledOnce()
    expect((reconnect as HTMLButtonElement).disabled).toBe(true)

    await act(async () => resolve())
  })

  it('keeps reconnect reachable while the transport is open but wedged, and when offline', () => {
    renderPanel()
    expect(screen.getByRole('button', { name: copy.reconnectDevice })).toBeTruthy()

    cleanup()
    renderPanel({ gatewayState: 'closed' })
    expect(screen.getByRole('button', { name: copy.reconnectDevice })).toBeTruthy()
  })
})

describe('GatewayMenuPanel mode and actions', () => {
  it('shows View activity in both modes and hides the system panel in Simple', () => {
    const onOpenLogs = vi.fn()
    const onOpenSystem = vi.fn()
    const onClose = vi.fn()
    renderPanel({ onClose, onOpenLogs, onOpenSystem })

    fireEvent.click(screen.getByRole('button', { name: copy.viewActivity }))
    expect(onOpenLogs).toHaveBeenCalledOnce()
    expect(onClose).toHaveBeenCalledOnce()
    expect(screen.getByRole('button', { name: copy.openSystem })).toBeTruthy()

    cleanup()
    setInterfaceMode('simple')
    renderPanel({ onOpenLogs, onOpenSystem })

    expect(screen.getByRole('button', { name: copy.viewActivity })).toBeTruthy()
    expect(screen.queryByRole('button', { name: copy.openSystem })).toBeNull()
    expect(screen.queryByRole('button', { name: en.commandCenter.restartGateway })).toBeNull()
  })

  it('hides Address in Simple and shows it in Advanced', () => {
    renderPanel({ address: 'lab.example.com' })
    expect(screen.getByText('lab.example.com')).toBeTruthy()

    cleanup()
    setInterfaceMode('simple')
    renderPanel({ address: 'lab.example.com' })
    expect(screen.queryByText('lab.example.com')).toBeNull()
  })

  it('asks with the existing Restart copy and only restarts on confirm', async () => {
    renderPanel({ gatewayState: 'closed' })

    fireEvent.click(screen.getByRole('button', { name: en.commandCenter.restartGateway }))
    expect($confirmRequest.get()?.title).toBe(copy.restartTitle)
    expect($confirmRequest.get()?.description).toBe(copy.restartBody)
    expect(mocks.restart).not.toHaveBeenCalled()

    await act(async () => $confirmRequest.get()!.resolve(false))
    expect(mocks.restart).not.toHaveBeenCalled()

    fireEvent.click(screen.getByRole('button', { name: en.commandCenter.restartGateway }))
    await act(async () => $confirmRequest.get()!.resolve(true))
    expect(mocks.restart).toHaveBeenCalledOnce()
  })

  it('runs the trailing ordering commands and honours their disabled states', () => {
    const onMove = vi.fn()
    renderPanel({ moveDownDisabled: true, onMove })

    fireEvent.click(screen.getByRole('button', { name: en.sidebar.gatewayGroups.moveUp }))
    expect(onMove).toHaveBeenLastCalledWith(-1)

    const down = screen.getByRole('button', { name: en.sidebar.gatewayGroups.moveDown })
    expect((down as HTMLButtonElement).disabled).toBe(true)
    fireEvent.click(down)
    expect(onMove).toHaveBeenCalledOnce()
  })
})

describe('GatewayMenuPanel status truth', () => {
  it('never calls an unknown readiness probe Ready', () => {
    renderPanel({ inferenceStatus: { ready: false, reason: null, checksDisagree: false, source: 'fallback' } })

    expect(screen.getByText(copy.connected)).toBeTruthy()
    expect(screen.getByText(copy.checkingInference)).toBeTruthy()
    expect(screen.queryByText(copy.inferenceReady)).toBeNull()
  })

  it('shows a real probe result and its failure reason', () => {
    renderPanel({
      inferenceStatus: { ready: false, reason: 'Model missing', checksDisagree: false, source: 'runtime_check' }
    })

    expect(screen.getByText(copy.inferenceNotReady)).toBeTruthy()
    expect(screen.getByText('Model missing')).toBeTruthy()
  })
})

describe('GatewayMenuPanel ordering rows keyboard', () => {
  it('moves focus through action rows with the arrow keys', () => {
    renderPanel({ onMove: vi.fn() })

    const view = screen.getByRole('button', { name: copy.viewActivity })
    view.focus()
    fireEvent.keyDown(view, { key: 'ArrowDown' })
    expect(window.document.activeElement).toBe(screen.getByRole('button', { name: copy.openSystem }))

    fireEvent.keyDown(window.document.activeElement!, { key: 'ArrowUp' })
    expect(window.document.activeElement).toBe(screen.getByRole('button', { name: copy.viewActivity }))
  })
})
