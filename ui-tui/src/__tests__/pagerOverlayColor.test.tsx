import { PassThrough } from 'node:stream'

import { renderSync } from '@hermes/ink'
import chalk from 'chalk'
import React from 'react'
import { afterEach, beforeEach, expect, it } from 'vitest'

import { GatewayProvider } from '../app/gatewayContext.js'
import type { GatewayServices } from '../app/interfaces.js'
import { patchOverlayState, resetOverlayState } from '../app/overlayStore.js'
import { $uiState, patchUiState } from '../app/uiStore.js'
import { FloatingOverlays } from '../components/appOverlays.js'
import { DEFAULT_THEME } from '../theme.js'

const ESC = '\u001b'
const colorLevel = chalk.level
const initialUi = $uiState.get()

beforeEach(() => {
  chalk.level = 3
})

afterEach(() => {
  chalk.level = colorLevel
  resetOverlayState()
  $uiState.set(initialUi)
})

// The pager (/status, /config, /logs, ...) must paint its body in the skin's text color.
// Without an explicit color the body falls back to the terminal's default
// foreground, which the legacy Windows console caches when the window opens,
// so neither a skin nor a later palette change can restyle it (#172593).
it('paints pager body lines in the theme text color', () => {
  const text = '#66FF66'

  patchUiState({ theme: { ...DEFAULT_THEME, color: { ...DEFAULT_THEME.color, text } } })
  patchOverlayState({ pager: { lines: ['Session ID: abc123'], offset: 0, title: 'Status' } })

  const stdout = Object.assign(new PassThrough(), { columns: 80, rows: 24 })
  let output = ''

  stdout.on('data', chunk => {
    output += chunk.toString()
  })

  const view = renderSync(
    <GatewayProvider value={{ gw: {} } as unknown as GatewayServices}>
      <FloatingOverlays
        cols={80}
        compIdx={0}
        completions={[]}
        nativeMode
        onActiveSessionClose={async () => null}
        onActiveSessionSelect={() => {}}
        onModelSelect={() => {}}
        onNewLiveSession={() => {}}
        onNewPromptSession={() => {}}
        onResumeSelect={() => {}}
        pagerPageSize={10}
      />
    </GatewayProvider>,
    {
      patchConsole: false,
      stdin: new PassThrough() as unknown as NodeJS.ReadStream,
      stdout: stdout as unknown as NodeJS.WriteStream
    }
  )

  view.unmount()
  view.cleanup()

  // The last style code before the body text is 0x66, 0xFF, 0x66 as a truecolor foreground.
  const before = output.slice(0, output.indexOf('Session ID: abc123'))

  expect(before.slice(before.lastIndexOf(`${ESC}[`))).toBe(`${ESC}[38;2;102;255;102m`)
})
