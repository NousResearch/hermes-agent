import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'
import { $localModelsEnabled } from '@/store/local-models-flag'
import { $connection } from '@/store/session'
import { $statusbarHiddenIds, STATUSBAR_HIDDEN_BY_DEFAULT } from '@/store/statusbar-prefs'

const { getLocalHardware, getLocalTopProcesses } = vi.hoisted(() => ({
  getLocalHardware: vi.fn().mockResolvedValue({
    gpu_name: 'NVIDIA Test GPU',
    gpu_util_percent: 10,
    vram_total_bytes: 12 << 30,
    vram_used_bytes: 11 << 30,
    vram_usable_bytes: 10 << 30,
    ram_total_bytes: 32 << 30,
    ram_available_bytes: 16 << 30,
    uma: false
  }),
  getLocalTopProcesses: vi.fn((metric: string) =>
    Promise.resolve({
      metric,
      unit: metric === 'gpu_util' ? 'percent' : 'bytes',
      processes:
        metric === 'vram'
          ? [
              { name: 'llama-server.exe', count: 1, value: 7.5 * (1 << 30) },
              { name: 'msedgewebview2.exe', count: 5, value: 589 * (1 << 20) }
            ]
          : [{ name: 'dwm.exe', count: 1, value: metric === 'gpu_util' ? 4.9 : 300 * (1 << 20) }]
    })
  )
}))

vi.mock('@/hermes', () => ({ getLocalHardware, getLocalTopProcesses }))

import { formatProcessValue } from './system-resources-processes'
import { useSystemResourcesStatusbarItem } from './system-resources-statusbar'

// The bar item hands its panel to the statusbar dropdown; render it the same way.
function Panel() {
  const item = useSystemResourcesStatusbarItem()

  return <>{item.menuContent as ReactNode}</>
}

async function renderPanel(): Promise<void> {
  $localModelsEnabled.set(true)
  $statusbarHiddenIds.set([])
  render(<Panel />)
  await waitFor(() => expect(getLocalHardware).toHaveBeenCalled())
  await screen.findByText('GPU memory')
}

function meter(label: string): HTMLElement {
  return screen.getByText(label).closest('button') as HTMLElement
}

describe('system resources: what drives each meter', () => {
  afterEach(() => {
    getLocalTopProcesses.mockClear()
    getLocalHardware.mockClear()
    $statusbarHiddenIds.set([...STATUSBAR_HIDDEN_BY_DEFAULT])
    $connection.set(null)
    delete (window as { hermesDesktop?: unknown }).hermesDesktop
  })

  it('reads processes only after a meter is opened, then lists them biggest first', async () => {
    await renderPanel()
    expect(getLocalTopProcesses).not.toHaveBeenCalled()

    fireEvent.click(meter('GPU memory'))

    expect(await screen.findByText('llama-server.exe')).toBeTruthy()
    expect(getLocalTopProcesses).toHaveBeenCalledWith('vram')
    expect(meter('GPU memory').getAttribute('aria-expanded')).toBe('true')
    // A browser's children fold into one row with a count.
    expect(screen.getByText('×5')).toBeTruthy()
    expect(screen.getByText('7.5 GB')).toBeTruthy()
  })

  it('keeps one meter open at a time and stops reading the one it closed', async () => {
    await renderPanel()
    fireEvent.click(meter('GPU memory'))
    await screen.findByText('llama-server.exe')

    fireEvent.click(meter('RAM'))
    await waitFor(() => expect(getLocalTopProcesses).toHaveBeenCalledWith('ram'))
    expect(screen.queryByText('llama-server.exe')).toBeNull()
    expect(meter('GPU memory').getAttribute('aria-expanded')).toBe('false')

    // Clicking the open meter again closes it.
    fireEvent.click(meter('RAM'))
    expect(meter('RAM').getAttribute('aria-expanded')).toBe('false')
  })

  it('offers the OS process manager for a local backend and hides it for a remote one', async () => {
    const openSystemMonitor = vi.fn().mockResolvedValue({ ok: true })
    ;(window as { hermesDesktop?: unknown }).hermesDesktop = { openSystemMonitor }
    $connection.set({ mode: 'local' } as HermesConnection)
    await renderPanel()

    const door = screen.getByRole('button', { name: 'Open Task Manager' })
    await act(async () => fireEvent.click(door))
    expect(openSystemMonitor).toHaveBeenCalledTimes(1)

    act(() => $connection.set({ mode: 'remote' } as HermesConnection))
    expect(screen.queryByRole('button', { name: 'Open Task Manager' })).toBeNull()
  })

  it('formats memory and utilization the way the meters do', () => {
    expect(formatProcessValue(7.5 * (1 << 30), 'bytes')).toBe('7.5 GB')
    expect(formatProcessValue(300 * (1 << 20), 'bytes')).toBe('300 MB')
    expect(formatProcessValue(4.9, 'percent')).toBe('5%')
  })
})
