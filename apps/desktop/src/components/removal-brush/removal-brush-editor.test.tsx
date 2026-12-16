import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { useReducer, useState } from 'react'
import { afterEach, expect, it } from 'vitest'

import { I18nProvider } from '@/i18n/context'
import { exportRemovalMask } from '@/lib/removal-mask/capability'
import { createMaskDocument, type MaskDocument, maskReducer, type StrokeMode } from '@/lib/removal-mask/mask'
import { displayToOriginal } from '@/lib/removal-mask/orientation'
import { decodeStoredPng } from '@/lib/removal-mask/png'

import { RemovalBrushControls, RemovalBrushSurface } from './removal-brush-editor'

// Synthetic rotated photo: stored 40x24, EXIF 6, shown 24 wide x 40 tall at 2x.
const original = { height: 24, width: 40 }
let latest: MaskDocument | null = null

afterEach(() => {
  cleanup()
  latest = null
})

function Harness() {
  const [doc, dispatch] = useReducer(maskReducer, undefined, () => createMaskDocument(original, 6))
  const [mode, setMode] = useState<StrokeMode>('add')
  latest = doc

  return (
    <div>
      <RemovalBrushSurface dispatch={dispatch} doc={doc} mode={mode} radius={1} />
      <RemovalBrushControls dispatch={dispatch} doc={doc} mode={mode} onModeChange={setMode} />
    </div>
  )
}

async function mount() {
  await act(async () => {
    render(
      <I18nProvider configClient={{ getConfig: async () => ({}), saveConfig: async () => ({ ok: true }) }}>
        <Harness />
      </I18nProvider>
    )
  })
  const svg = screen.getByTestId('removal-brush-surface')
  svg.getBoundingClientRect = () => ({ bottom: 80, height: 80, left: 0, right: 48, top: 0, width: 48, x: 0, y: 0, toJSON: () => ({}) })

  return svg
}

function brush(svg: Element, points: Array<[number, number]>) {
  const [first, ...rest] = points
  fireEvent.pointerDown(svg, { buttons: 1, clientX: first[0], clientY: first[1], pointerId: 1 })

  for (const [x, y] of rest) {
    fireEvent.pointerMove(svg, { buttons: 1, clientX: x, clientY: y, pointerId: 1 })
  }

  fireEvent.pointerUp(svg, { pointerId: 1 })
}

it('brushes on a rotated photo with localized undo/redo and exports original-space pixels', async () => {
  const svg = await mount()

  // Client px are 2x display px. Stroke A near the top of the shown image, stroke B lower.
  brush(svg, [[4, 4], [20, 4]])
  brush(svg, [[4, 60], [20, 60]])
  expect(svg.querySelectorAll('mask path')).toHaveLength(2)

  fireEvent.click(screen.getByRole('button', { name: 'Undo' }))
  expect(svg.querySelectorAll('mask path')).toHaveLength(1)

  const out = exportRemovalMask(latest!, 'alpha-transparent')
  expect([out.width, out.height, out.space]).toEqual([40, 24, 'original'])
  const alpha = (p: { x: number; y: number }) => decodeStoredPng(out.png).data[(Math.floor(p.y) * 40 + Math.floor(p.x)) * 4 + 3]
  // Stroke A's display midpoint (6, 2) lives at original (2, 18); stroke B's (6, 30) at (30, 18) is gone.
  const a = displayToOriginal({ x: 6, y: 2 }, original, 6)
  const b = displayToOriginal({ x: 6, y: 30 }, original, 6)
  expect(a).toEqual({ x: 2, y: 18 })
  expect(alpha(a)).toBe(0)
  expect(alpha(b)).toBe(255)

  fireEvent.click(screen.getByRole('button', { name: 'Redo' }))
  expect(svg.querySelectorAll('mask path')).toHaveLength(2)

  // Erase mode paints black into the preview mask, exactly what export clears.
  fireEvent.click(screen.getByRole('button', { name: 'Erase' }))
  brush(svg, [[4, 4], [20, 4]])
  expect(svg.querySelectorAll('mask path[data-mode="erase"]')).toHaveLength(1)
  expect(decodeStoredPng(exportRemovalMask(latest!, 'alpha-transparent').png).data[(18 * 40 + 2) * 4 + 3]).toBe(255)
})
