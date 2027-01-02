import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import { I18nProvider } from '@/i18n'
import type { LocalHardware } from '@/types/hermes'

import { LocalModelsHardwareSection } from './local-models-hardware-section'
import { LocalModelsOwnerProvider } from './local-models-owner'

afterEach(cleanup)

// Real byte counts, not bitwise shifts: `96 << 30` overflows JS 32-bit
// bitwise and silently reads 0 (or negative), so fixtures use `N * (2 ** 30)`
// (#146401).
const base: LocalHardware = {
  uma: false,
  vram_total_bytes: 96 * (2 ** 30),
  vram_usable_bytes: 90 * (2 ** 30),
  ram_total_bytes: 256 * (2 ** 30),
  ram_available_bytes: 200 * (2 ** 30),
  vram_label: '96.0 GB',
  gpu_name: 'NVIDIA RTX PRO 6000 A',
  gpu_util_percent: 0,
  vram_used_bytes: 0
}

// The section reads the current owner for its "hardware on <machine>" title,
// so it must render inside LocalModelsOwnerProvider — exactly as the settings
// pane does in the app (local-models-settings.tsx). connectionId null means the
// local machine, so the title stays the plain hardwareTitle.
it('keeps a one-card machine on a single name', () => {
  render(
    <I18nProvider configClient={null}>
      <LocalModelsOwnerProvider value={{ connectionId: null, profile: 'default' }}>
        <LocalModelsHardwareSection hardware={base} />
      </LocalModelsOwnerProvider>
    </I18nProvider>
  )

  expect(screen.getByText('NVIDIA RTX PRO 6000 A')).toBeTruthy()
  expect(screen.queryByText(/GPU 1/)).toBeNull()
  // The displayed capacity proves the byte fixtures survive rendering: a
  // 32-bit shift would read 0 and render '0.0 GB GPU memory'.
  expect(screen.getByText('96.0 GB GPU memory')).toBeTruthy()
  expect(screen.getByText('256.0 GB RAM')).toBeTruthy()
})

it('lists every installed GPU on the machine row', () => {
  render(
    <I18nProvider configClient={null}>
      <LocalModelsOwnerProvider value={{ connectionId: null, profile: 'default' }}>
        <LocalModelsHardwareSection
          hardware={{
            ...base,
            gpus: [
              {
                index: 0,
                name: 'NVIDIA RTX PRO 6000 A',
                util_percent: 0,
                vram_used_bytes: 0,
                vram_total_bytes: 96 * (2 ** 30),
                vram_free_bytes: 96 * (2 ** 30)
              },
              {
                index: 1,
                name: 'NVIDIA RTX PRO 6000 B',
                util_percent: 0,
                vram_used_bytes: 0,
                vram_total_bytes: 96 * (2 ** 30),
                vram_free_bytes: 96 * (2 ** 30)
              }
            ]
          }}
        />
      </LocalModelsOwnerProvider>
    </I18nProvider>
  )

  // Per-card VRAM rendering: each row carries its own displayed capacity.
  expect(screen.getByText(/GPU 0 · NVIDIA RTX PRO 6000 A · 96\.0 GB GPU memory/)).toBeTruthy()
  expect(screen.getByText(/GPU 1 · NVIDIA RTX PRO 6000 B · 96\.0 GB GPU memory/)).toBeTruthy()
})