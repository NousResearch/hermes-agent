import { fireEvent, render, renderHook, waitFor, within } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { $localModelsEnabled } from '@/store/local-models-flag'
import { $statusbarHiddenIds, STATUSBAR_HIDDEN_BY_DEFAULT } from '@/store/statusbar-prefs'
import type { LocalHardware } from '@/types/hermes'

const { getLocalHardware } = vi.hoisted(() => ({ getLocalHardware: vi.fn() }))
vi.mock('@/hermes', () => ({ getLocalHardware }))
import { useSystemResourcesStatusbarItem } from './system-resources-statusbar'

const GiB = 2 ** 30

const base: LocalHardware = {
  gpu_name: 'Same GPU',
  gpu_util_percent: 10,
  vram_total_bytes: 32 * GiB,
  vram_used_bytes: 8 * GiB,
  vram_usable_bytes: 30 * GiB,
  vram_label: '32 GB',
  ram_total_bytes: 128 * GiB,
  ram_available_bytes: 64 * GiB,
  uma: false
}

// The single-card chip is byte-identical to upstream: toFixed(0)+'G' helper,
// top-level fields, no 'GiB' anywhere in the string.
const SINGLE_CHIP = 'GPU 10% · 8G/32G'

afterEach(() => {
  getLocalHardware.mockClear()
  vi.restoreAllMocks()
  $statusbarHiddenIds.set([...STATUSBAR_HIDDEN_BY_DEFAULT])
})

function mount(hardware: LocalHardware) {
  getLocalHardware.mockResolvedValue(hardware)
  $localModelsEnabled.set(true)
  $statusbarHiddenIds.set([])
  vi.spyOn(globalThis.document, 'hidden', 'get').mockReturnValue(false)
  return renderHook(() => useSystemResourcesStatusbarItem())
}

// Multi-card labels end in 'GiB'; settle on that substring.
async function shownMulti(hardware: LocalHardware) {
  const hook = mount(hardware)
  await waitFor(() => expect(String(hook.result.current.label)).toContain('GiB'))
  return hook
}

// Single-card chips never contain 'GiB'; settle on the exact upstream string.
async function shownSingle(hardware: LocalHardware) {
  const hook = mount(hardware)
  await waitFor(() => expect(hook.result.current.label).toBe(SINGLE_CHIP))
  return hook
}

// The utilization fill is the first inline-width span in a row (the bar
// track itself carries no style, so this selects fills only).
function rowFills(menu: ReturnType<typeof render>, regionName: string): HTMLElement[] {
  const region = menu.getByRole('region', { name: regionName })
  return [...region.querySelectorAll<HTMLElement>('span[style*="width"]')]
}

it('shows both duplicate-name GPUs, physical total, and RAM in the actual menu', async () => {
  const hook = await shownMulti({
    ...base,
    gpus: [
      { index: 0, name: 'Same GPU', util_percent: 10, vram_used_bytes: 8 * GiB, vram_total_bytes: 32 * GiB, vram_free_bytes: 24 * GiB },
      { index: 1, name: 'Same GPU', util_percent: 90, vram_used_bytes: 24 * GiB, vram_total_bytes: 32 * GiB, vram_free_bytes: 8 * GiB }
    ]
  })

  // Aggregate-only chip: mean 50%, physical 32/64 GiB — not a per-index list.
  expect(hook.result.current.label).toBe('Σ GPU 50% · VRAM 32.0/64.0 GiB')
  // The rail tooltip is gone: the aggregation facts live in the popover's
  // hover-triggered info bubble instead.
  expect(hook.result.current.title).toBeUndefined()
  // Compact popover: 288px for multi-GPU (w-72), not the old 320px.
  expect(hook.result.current.menuClassName).toBe('w-72 p-0')

  const menu = render(<>{hook.result.current.menuContent}</>)

  // Compact rows keyed per index so duplicate names stay distinct, plus the
  // summary section that mirrors the row structure.
  expect(menu.getByRole('region', { name: 'GPU 0 · Same GPU' })).toBeTruthy()
  expect(menu.getByRole('region', { name: 'GPU 1 · Same GPU' })).toBeTruthy()
  expect(menu.getByText('GPU ∑')).toBeTruthy()

  // RAM row keeps the compact 'X.X/X.X GB' spelling in the summary section.
  expect(menu.getByText('64.0/128.0 GB')).toBeTruthy()

  for (const [index, util] of [
    [0, 10],
    [1, 90]
  ] as const) {
    const region = menu.getByRole('region', { name: `GPU ${index} · Same GPU` })
    expect(within(region).getByText(`${util}%`)).toBeTruthy()
  }

  // Threshold colors come from theme tokens: 10% → green, 90% → red.
  expect(rowFills(menu, 'GPU 0 · Same GPU')[0].className).toContain('bg-(--ui-green)')
  expect(rowFills(menu, 'GPU 1 · Same GPU')[0].className).toContain('bg-(--ui-red)')

  hook.unmount()
})

it('colors each row by threshold: green <70, amber 70–85, red >85', async () => {
  const hook = await shownMulti({
    ...base,
    gpus: [69, 70, 85, 86].map((util, index) => ({
      index,
      name: `GPU ${index}`,
      util_percent: util,
      vram_used_bytes: 16 * GiB,
      vram_total_bytes: 32 * GiB,
      vram_free_bytes: 16 * GiB
    }))
  })

  const menu = render(<>{hook.result.current.menuContent}</>)
  const utilClass = (index: number) => rowFills(menu, `GPU ${index} · GPU ${index}`)[0].className

  expect(utilClass(0)).toContain('bg-(--ui-green)')
  expect(utilClass(1)).toContain('bg-(--ui-yellow)')
  expect(utilClass(2)).toContain('bg-(--ui-yellow)')
  expect(utilClass(3)).toContain('bg-(--ui-red)')

  hook.unmount()
})

it('preserves zero, marks unavailable readings and incomplete sums unknown', async () => {
  const hook = await shownMulti({
    ...base,
    gpus: [
      { index: 0, name: 'A', util_percent: 0, vram_used_bytes: 0, vram_total_bytes: 32 * GiB, vram_free_bytes: 32 * GiB },
      { index: 1, name: 'B', util_percent: null, vram_used_bytes: null, vram_total_bytes: null, vram_free_bytes: null }
    ]
  })

  // GPU 1's missing readings keep every aggregate unknown — zero stays 0,
  // never a partial sum or a silent zero.
  expect(hook.result.current.label).toBe('Σ GPU — · VRAM —/— GiB')

  const menu = render(<>{hook.result.current.menuContent}</>)

  const zero = within(menu.getByRole('region', { name: 'GPU 0 · A' }))
  expect(zero.getByText('0%')).toBeTruthy()
  expect(zero.getByText('0.0/32.0 GiB')).toBeTruthy()
  // A zero reading is a real number: both of GPU 0's bars (utilization and
  // VRAM) render at 0 width; nothing else in this fixture hits exactly 0%.
  const zeroRegion = menu.getByRole('region', { name: 'GPU 0 · A' })
  expect(zeroRegion.querySelectorAll('[style*="width: 0%"]')).toHaveLength(2)

  const unknown = within(menu.getByRole('region', { name: 'GPU 1 · B' }))
  expect(unknown.getByText('—')).toBeTruthy()
  expect(unknown.getByText('—/— GiB')).toBeTruthy()
  // A missing reading renders the track only — no fill at all.
  expect(rowFills(menu, 'GPU 1 · B')).toHaveLength(0)

  const aggregate = menu.getByRole('region', { name: 'GPU aggregate' })
  expect(within(aggregate).getByText('—/— GiB')).toBeTruthy()
  // The info bubble states the aggregation facts, one per line.
  expect(within(aggregate).getByText('arithmetic mean across GPUs')).toBeTruthy()
  expect(within(aggregate).getByText('sum of physical used/total memory (not pooled inference capacity)')).toBeTruthy()
  expect(within(aggregate).getByText('missing reading')).toBeTruthy()

  hook.unmount()
})

it('reveals the full GPU name above the row on hover and retracts on leave', async () => {
  const hook = await shownMulti({
    ...base,
    gpus: [
      { index: 0, name: 'NVIDIA GeForce RTX 5090', util_percent: 10, vram_used_bytes: 8 * GiB, vram_total_bytes: 32 * GiB, vram_free_bytes: 24 * GiB },
      { index: 1, name: 'Second Card', util_percent: 20, vram_used_bytes: 8 * GiB, vram_total_bytes: 32 * GiB, vram_free_bytes: 24 * GiB }
    ]
  })

  const menu = render(<>{hook.result.current.menuContent}</>)
  const row = menu.getByRole('region', { name: 'GPU 0 · NVIDIA GeForce RTX 5090' })
  const name = within(row).getByText('NVIDIA GeForce RTX 5090')

  // Rest: the name is collapsed above the row (bottom stays fixed).
  expect(name.style.opacity).toBe('0')

  fireEvent.mouseEnter(row)
  expect(name.style.opacity).toBe('1')
  expect(name.style.maxHeight).toBe('1.5em')

  fireEvent.mouseLeave(row)
  expect(name.style.opacity).toBe('0')
  expect(name.style.maxHeight).toMatch(/^0(px)?$/)

  hook.unmount()
})

it('opens the info bubble above the icon on hover and closes on leave', async () => {
  const hook = await shownMulti({
    ...base,
    gpus: [
      { index: 0, name: 'A', util_percent: 10, vram_used_bytes: 8 * GiB, vram_total_bytes: 32 * GiB, vram_free_bytes: 24 * GiB },
      { index: 1, name: 'B', util_percent: 20, vram_used_bytes: 8 * GiB, vram_total_bytes: 32 * GiB, vram_free_bytes: 24 * GiB }
    ]
  })

  const menu = render(<>{hook.result.current.menuContent}</>)
  const bubble = menu.container.querySelector('[data-slot="system-resources-info-bubble"]') as HTMLElement

  // Rest: hidden, but positioned ABOVE the icon (never below).
  expect(bubble.style.visibility).toBe('hidden')
  expect(bubble.style.bottom).toContain('calc(100%')

  const icon = menu.getByText('i')
  fireEvent.mouseEnter(icon)
  expect(bubble.style.visibility).toBe('visible')
  expect(bubble.style.opacity).toBe('1')

  fireEvent.mouseLeave(icon)
  expect(bubble.style.visibility).toBe('hidden')

  hook.unmount()
})

it('uses first-device compatibility fields when the array is absent or empty', async () => {
  // Older backends: no gpus field — the top-level fields describe GPU 0, and
  // the chip is the exact upstream single-card string.
  const legacy = await shownSingle(base)
  expect(legacy.result.current.title).toBeUndefined()
  const legacyMenu = render(<>{legacy.result.current.menuContent}</>)
  expect(legacyMenu.queryByRole('region')).toBeNull()
  expect(legacyMenu.getByText('8.0 GB / 32.0 GB')).toBeTruthy()
  legacy.unmount()
  legacyMenu.unmount()

  // An explicit empty array with gpu_name present also falls back to the
  // top-level fields (gpuReadings), and the UMA note renders.
  const empty = await shownSingle({ ...base, gpus: [], uma: true })
  const emptyMenu = render(<>{empty.result.current.menuContent}</>)
  expect(emptyMenu.container.textContent).toMatch(/unified|shared/i)
  expect(emptyMenu.getByText('64.0 GB / 128.0 GB')).toBeTruthy()
  empty.unmount()
})

it.each([
  [
    'new backend, exactly one card',
    (b: LocalHardware): LocalHardware => ({
      ...b,
      gpus: [
        { index: 0, name: 'Same GPU', util_percent: 10, vram_used_bytes: 8 * GiB, vram_total_bytes: 32 * GiB, vram_free_bytes: 24 * GiB }
      ]
    })
  ],
  ['legacy backend, no gpus field', (b: LocalHardware): LocalHardware => b]
])('single-GPU rendering stays byte-identical to upstream (%s)', async (_, make) => {
  const hook = await shownSingle(make(base))

  // The exact upstream chip string — the single-card path is untouched.
  expect(hook.result.current.label).toBe(SINGLE_CHIP)
  expect(hook.result.current.title).toBeUndefined()
  expect(hook.result.current.menuClassName).toBe('w-64 p-0')

  const menu = render(<>{hook.result.current.menuContent}</>)

  // No GPU-indexed sections, no summary section, no compact rows.
  expect(menu.queryByRole('region')).toBeNull()
  expect(menu.queryByText('GPU ∑')).toBeNull()
  expect(menu.queryByText('GPU 0 · Same GPU')).toBeNull()

  // The plain single-card rows: utilization + VRAM + RAM, upstream helpers.
  expect(menu.getByText('10%')).toBeTruthy()
  expect(menu.getByText('8.0 GB / 32.0 GB')).toBeTruthy()
  expect(menu.getByText('64.0 GB / 128.0 GB')).toBeTruthy()

  // The header keeps the single card's name (upstream behavior).
  expect(menu.getByText('Same GPU')).toBeTruthy()

  hook.unmount()
})

it.each([0, 100])('averages %s%% across devices rather than summing utilization', async util => {
  const hook = await shownMulti({
    ...base,
    gpus: [0, 1].map(index => ({
      index,
      name: 'Same GPU',
      util_percent: util,
      vram_used_bytes: 0,
      vram_total_bytes: 32 * GiB,
      vram_free_bytes: 32 * GiB
    }))
  })

  // Mean, not sum: 0+0 stays 0%, 100+100 stays 100%.
  expect(hook.result.current.label).toBe(`Σ GPU ${util}% · VRAM 0.0/64.0 GiB`)
  hook.unmount()
})

it('stays hidden and never polls without the --local flag', async () => {
  $localModelsEnabled.set(false)
  $statusbarHiddenIds.set([])

  const { result, unmount } = renderHook(() => useSystemResourcesStatusbarItem())
  await waitFor(() => expect(result.current.hidden).toBe(true))

  // Hidden means absent from the bar AND no backend spawn.
  expect(result.current.hidden).toBe(true)
  expect(getLocalHardware).not.toHaveBeenCalled()

  unmount()
})