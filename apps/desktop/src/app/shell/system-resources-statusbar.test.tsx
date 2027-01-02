import { act, cleanup, render, renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $localModelsEnabled } from '@/store/local-models-flag'
import { $statusbarHiddenIds, STATUSBAR_HIDDEN_BY_DEFAULT } from '@/store/statusbar-prefs'

// The poll fires getLocalHardware() every 5s while the item is shown; the
// backend spawns nvidia-smi per poll, so a hidden window must stop polling
// entirely and resume on visibilitychange (#120262).
const { getLocalHardware } = vi.hoisted(() => ({
  getLocalHardware: vi.fn().mockResolvedValue({
    gpu_name: 'NVIDIA Test GPU',
    gpu_util_percent: 10,
    vram_total_bytes: 8 << 30,
    vram_used_bytes: 1 << 30,
    vram_usable_bytes: 6 << 30,
    ram_total_bytes: 32 << 30,
    ram_available_bytes: 16 << 30,
    uma: false
  })
}))

vi.mock('@/hermes', () => ({ getLocalHardware }))

import { useSystemResourcesStatusbarItem } from './system-resources-statusbar'

describe('system-resources statusbar polling', () => {
  afterEach(() => {
    getLocalHardware.mockClear()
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
})

describe('system-resources statusbar cards', () => {
  const GIB = 1 << 30

  const host = {
    gpu_name: 'NVIDIA GeForce RTX 4060 Ti',
    gpu_util_percent: 34,
    vram_total_bytes: 16 * GIB,
    vram_used_bytes: 9 * GIB,
    vram_usable_bytes: 14 * GIB,
    vram_label: '16 GB',
    ram_total_bytes: 64 * GIB,
    ram_available_bytes: 32 * GIB,
    uma: false
  }

  const first = { index: 0, name: host.gpu_name, util_percent: 34, vram_used_bytes: 9 * GIB, vram_total_bytes: 16 * GIB }

  afterEach(() => {
    cleanup()
    $statusbarHiddenIds.set([...STATUSBAR_HIDDEN_BY_DEFAULT])
  })

  async function shown(hardware: object) {
    getLocalHardware.mockResolvedValueOnce(hardware)
    $localModelsEnabled.set(true)
    $statusbarHiddenIds.set([])
    const { result, unmount } = renderHook(() => useSystemResourcesStatusbarItem())
    await waitFor(() => expect(result.current.label).toContain('GPU'))
    const { container } = render(<>{result.current.menuContent as ReactNode}</>)
    const answer = { cards: [...container.querySelectorAll('[data-slot="system-resources-gpu"]')], container, label: result.current.label }
    unmount()

    return answer
  }

  it('shows each card with its own load and memory, and keeps the item short', async () => {
    const second = { index: 1, name: 'NVIDIA GeForce RTX 4090', util_percent: 91, vram_used_bytes: 20 * GIB, vram_total_bytes: 24 * GIB }
    const { cards, container, label } = await shown({ ...host, gpus: [first, second] })

    // Every card's load, not just the busiest, over the summed memory.
    expect(label).toBe('GPU 34% | 91% · 29G/40G')
    // Each card is its own top-bordered section, so the groups read as blocks.
    expect(cards.map(card => card.className)).toEqual(
      cards.map(() => expect.stringContaining('border-t'))
    )
    expect(container.querySelectorAll('.border-t').length).toBeGreaterThanOrEqual(3) // two cards + RAM
    expect(cards.map(card => card.textContent)).toEqual([
      'GPU 0 · NVIDIA GeForce RTX 4060 TiGPU utilization34%GPU memory9.0 GB / 16.0 GB',
      'GPU 1 · NVIDIA GeForce RTX 4090GPU utilization91%GPU memory20.0 GB / 24.0 GB'
    ])
  })

  it('reads a figure a card does not report as unknown, and an idle card as zero', async () => {
    const silent = { index: 1, name: 'NVIDIA GeForce GT 710', util_percent: null, vram_used_bytes: 0, vram_total_bytes: 2 * GIB }
    const { cards, label } = await shown({ ...host, gpus: [first, silent] })

    expect(label).toBe('GPU 34% | — · 9G/18G')
    expect(cards[1].textContent).toBe('GPU 1 · NVIDIA GeForce GT 710GPU utilization—GPU memory0.0 GB / 2.0 GB')
  })

  it('never shows a sum as complete when a card leaves its figure out', async () => {
    const quiet = { index: 1, name: 'B', util_percent: 5, vram_used_bytes: null, vram_total_bytes: 24 * GIB }
    const { label } = await shown({ ...host, gpus: [first, quiet] })

    expect(label).toBe('GPU 34% | 5% · —/40G')
  })

  it('says the memory is shared only where it is', async () => {
    const note = 'Unified memory'
    const old = { index: 0, name: 'GT 710', util_percent: null, vram_used_bytes: GIB, vram_total_bytes: 2 * GIB }
    const fallback = { ...host, gpu_name: null, gpu_util_percent: null, vram_used_bytes: null, uma: true }
    const pooled = { ...first, vram_used_bytes: null, vram_total_bytes: null }

    const discrete = await shown({ ...fallback, gpus: [old, { ...first, index: 1 }] })
    expect(discrete.container.textContent).not.toContain(note)
    cleanup()

    const pool = await shown({ ...fallback, gpus: [pooled, { ...pooled, index: 1 }] })
    expect(pool.container.textContent).toContain(note)
    cleanup()

    const named = await shown({ ...host, uma: true, gpus: [first, { ...first, index: 1 }] })
    expect(named.container.textContent).toContain(note)
  })

  it('leaves a host with one card, or an older backend, as it was', async () => {
    const { cards, container, label } = await shown(host)

    expect(label).toBe('GPU 34% · 9G/16G')
    expect(cards).toHaveLength(0)
    expect(container.textContent).toContain('NVIDIA GeForce RTX 4060 Ti')
  })
})
