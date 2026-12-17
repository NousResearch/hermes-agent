import { act, render, renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $localModelsEnabled } from '@/store/local-models-flag'
import { $statusbarHiddenIds, STATUSBAR_HIDDEN_BY_DEFAULT } from '@/store/statusbar-prefs'

// The poll fires getLocalHardware() every 5s while the item is shown; the
// backend spawns nvidia-smi per poll, so a hidden window must stop polling
// entirely and resume on visibilitychange (#120262).
const { getLocalHardware, DEFAULT_HARDWARE } = vi.hoisted(() => {
  // GiB literals as products, not `n << 30`: JS shifts wrap at 32 bits, so
  // `8 << 30` is 0 and `6 << 30` is negative — only 1 GiB shifts survive.
  const GiB = 2 ** 30
  const DEFAULT_HARDWARE = {
    gpu_name: 'NVIDIA Test GPU',
    gpu_util_percent: 10,
    vram_total_bytes: 8 * GiB,
    vram_used_bytes: 1 * GiB,
    vram_usable_bytes: 6 * GiB,
    ram_total_bytes: 32 * GiB,
    ram_available_bytes: 16 * GiB,
    uma: false
  }
  return { getLocalHardware: vi.fn().mockResolvedValue(DEFAULT_HARDWARE), DEFAULT_HARDWARE }
})

vi.mock('@/hermes', () => ({ getLocalHardware }))

import { useSystemResourcesStatusbarItem } from './system-resources-statusbar'

describe('system-resources statusbar polling', () => {
  afterEach(() => {
    getLocalHardware.mockClear()
    getLocalHardware.mockResolvedValue(DEFAULT_HARDWARE)
    vi.restoreAllMocks()
    $statusbarHiddenIds.set([...STATUSBAR_HIDDEN_BY_DEFAULT])
    $localModelsEnabled.set(true)
  })

  async function renderShown() {
    $localModelsEnabled.set(true)
    $statusbarHiddenIds.set([])

    const { unmount } = renderHook(() => useSystemResourcesStatusbarItem())

    // Mount poll, plus nothing scheduled while the window is visible-but-idle
    // beyond the immediate one (POLL_MS is 5s; the fake timers below avoid it).
    await waitFor(() => expect(getLocalHardware).toHaveBeenCalled())

    return { unmount }
  }

  it('does not poll while the document is hidden', async () => {
    vi.spyOn(document, 'hidden', 'get').mockReturnValue(true)

    // Mounted while hidden: the mount poll bails out, so no call is expected —
    // give the effect a tick and assert the spawn never happened.
    $localModelsEnabled.set(true)
    $statusbarHiddenIds.set([])
    const { unmount } = renderHook(() => useSystemResourcesStatusbarItem())
    await act(async () => {})

    expect(getLocalHardware).not.toHaveBeenCalled()

    // Even the visibilitychange resume path must stay quiet while hidden.
    await act(async () => {
      document.dispatchEvent(new Event('visibilitychange'))
    })

    expect(getLocalHardware).not.toHaveBeenCalled()
    unmount()
  })

  it('resumes polling when the window becomes visible again', async () => {
    vi.spyOn(document, 'hidden', 'get').mockReturnValue(true)

    $localModelsEnabled.set(true)
    $statusbarHiddenIds.set([])
    const { unmount } = renderHook(() => useSystemResourcesStatusbarItem())
    await act(async () => {})
    expect(getLocalHardware).not.toHaveBeenCalled()

    vi.spyOn(document, 'hidden', 'get').mockReturnValue(false)
    await act(async () => {
      document.dispatchEvent(new Event('visibilitychange'))
    })

    await waitFor(() => expect(getLocalHardware).toHaveBeenCalledTimes(1))
    unmount()
  })

  it('stops polling and removes the listener on unmount', async () => {
    const { unmount } = await renderShown()
    getLocalHardware.mockClear()

    unmount()

    await act(async () => {
      document.dispatchEvent(new Event('visibilitychange'))
    })

    expect(getLocalHardware).not.toHaveBeenCalled()
  })

  it('keeps the single-GPU bar label on the flat fields', async () => {
    $localModelsEnabled.set(true)
    $statusbarHiddenIds.set([])

    const { result, unmount } = renderHook(() => useSystemResourcesStatusbarItem())
    await waitFor(() => expect(result.current.label).toBe('GPU 10% · 1G/8G'))
    unmount()
  })

  it('shows every GPU separately on a multi-GPU host', async () => {
    getLocalHardware.mockResolvedValue({
      ...DEFAULT_HARDWARE,
      gpu_name: 'NVIDIA Test GPU 0',
      gpu_util_percent: 10,
      gpus: [
        { name: 'NVIDIA Test GPU 0', util_percent: 10, vram_total_bytes: 8 * 2 ** 30, vram_used_bytes: 1 * 2 ** 30 },
        { name: 'NVIDIA Test GPU 1', util_percent: 42, vram_total_bytes: 24 * 2 ** 30, vram_used_bytes: 6 * 2 ** 30 }
      ]
    })
    $localModelsEnabled.set(true)
    $statusbarHiddenIds.set([])

    const { result, unmount } = renderHook(() => useSystemResourcesStatusbarItem())
    // Bar label: every card's utilization in driver order over the summed memory.
    await waitFor(() => expect(result.current.label).toBe('GPU 10% | 42% · 7G/32G'))

    // Menu: one indexed block per card, RAM below.
    const menu = render(<>{result.current.menuContent as ReactNode}</>)
    const text = menu.container.textContent ?? ''
    expect(text).toContain('GPU 0 · NVIDIA Test GPU 0')
    expect(text).toContain('GPU 1 · NVIDIA Test GPU 1')
    expect(text).toContain('1.0 GB / 8.0 GB')
    expect(text).toContain('6.0 GB / 24.0 GB')
    expect(text).toContain('16.0 GB / 32.0 GB')
    menu.unmount()
    unmount()
  })
})
