import { afterEach, beforeEach, expect, it, vi } from 'vitest'

const probe = vi.hoisted(() => ({ answer: (_hex: string) => {} }))

vi.mock('@hermes/ink', async original => ({
  ...(await original<object>()),
  onTerminalBackgroundChange: (listener: (hex: string) => void) => {
    probe.answer = listener
  }
}))

import { createGatewayEventHandler, syncThemeToTerminalBackground } from '../app/createGatewayEventHandler.js'
import { getUiState, resetUiState } from '../app/uiStore.js'
import { DARK_THEME, LIGHT_THEME } from '../theme.js'

const PAINT = '#1a1a2e'

beforeEach(() => {
  resetUiState()
  vi.stubEnv('HERMES_TUI_THEME', '')
  vi.stubEnv('HERMES_TUI_LIGHT', '')
  vi.stubEnv('HERMES_TUI_BACKGROUND', '#fafafa')
})

afterEach(() => vi.unstubAllEnvs())

it('under a skin that paints the background, ignores that paint but keeps a real host switch for /skin default', () => {
  const handle = createGatewayEventHandler({
    composer: {},
    gateway: { gw: {}, rpc: vi.fn() },
    session: { colsRef: { current: 80 } },
    submission: { submitRef: { current: vi.fn() } },
    system: { sys: vi.fn() },
    transcript: { appendMessage: vi.fn(), panel: vi.fn(), setHistoryItems: vi.fn() },
    voice: {}
  } as any)

  const skin = (colors: Record<string, string>) => handle({ payload: { colors }, type: 'skin.changed' } as any)

  syncThemeToTerminalBackground()

  skin({ background: PAINT })
  probe.answer(PAINT)
  skin({})
  expect(getUiState().theme.color.text).toBe(LIGHT_THEME.color.text)

  // The terminal went dark and dropped the skin's paint, so the answer is the host's own color.
  skin({ background: PAINT })
  probe.answer('#1e1e1e')
  skin({})
  expect(getUiState().theme.color.text).toBe(DARK_THEME.color.text)
})
