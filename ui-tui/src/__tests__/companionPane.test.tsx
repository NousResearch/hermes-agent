import { PassThrough } from 'stream'

import { Box, renderSync } from '@hermes/ink'
import { stripAnsi } from '@hermes/shared/ansi'
import React from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { useCompanion } from '../app/useCompanion.js'
import { CompanionPane } from '../components/appLayout.js'

vi.mock('../app/useCompanion.js', () => ({
  useCompanion: vi.fn()
}))

const opaqueCell = [255, 0, 0, 255, 0, 0, 255, 255]

const COMPANION_GLYPHS = new Set(['▀', '▄', '█'])

const firstGlyphCol = (line: string) => [...line].findIndex(ch => COMPANION_GLYPHS.has(ch))

const renderFrame = (element: React.ReactElement, columns = 40) => {
  const stdout = new PassThrough()
  const stdin = new PassThrough()
  const stderr = new PassThrough()
  let output = ''

  Object.assign(stdout, { columns, isTTY: false, rows: 12 })
  Object.assign(stdin, { isTTY: false })
  Object.assign(stderr, { isTTY: false })
  stdout.on('data', chunk => {
    output += chunk.toString()
  })

  const instance = renderSync(element, {
    patchConsole: false,
    stderr: stderr as unknown as NodeJS.WriteStream,
    stdin: stdin as unknown as NodeJS.ReadStream,
    stdout: stdout as unknown as NodeJS.WriteStream
  })

  instance.unmount()
  instance.cleanup()

  return stripAnsi(output)
    .split('\n')
    .map(line => line.replace(/\s+$/, ''))
}

describe('CompanionPane', () => {
  afterEach(() => {
    vi.mocked(useCompanion).mockReset()
  })

  it('overlays the bottom-right corner with a flat, right-aligned sprite', () => {
    const columns = 40
    vi.mocked(useCompanion).mockReturnValue({
      enabled: true,
      grid: [
        [opaqueCell, opaqueCell],
        [opaqueCell, opaqueCell]
      ],
      kitty: null
    })

    const lines = renderFrame(
      <Box flexDirection="column" height={8} position="relative" width={columns}>
        <CompanionPane />
      </Box>,
      columns
    )

    const cols = lines.map(firstGlyphCol).filter(col => col >= 0)
    expect(cols.length).toBeGreaterThanOrEqual(2)
    // Flat (no per-row drift) and right-aligned (a corner block, not full width).
    expect(new Set(cols).size).toBe(1)
    expect(cols[0]).toBeGreaterThan(columns / 2)
  })

  it('renders nothing when disabled', () => {
    vi.mocked(useCompanion).mockReturnValue({ enabled: false, grid: null, kitty: null })

    const lines = renderFrame(
      <Box flexDirection="column" height={8} position="relative" width={40}>
        <CompanionPane />
      </Box>
    )

    expect(lines.every(line => firstGlyphCol(line) < 0)).toBe(true)
  })
})
