import { beforeEach, expect, it, vi } from 'vitest'

const ctxFor = (ui: Record<string, unknown>) => {
  const rpc = vi.fn(async (_method: string, params: any) => ({ key: params?.key, value: params?.value }))

  return {
    ctx: { gateway: { gw: { isCanonical: true }, rpc }, sid: 'owner', transcript: { sys: vi.fn() }, ui } as any,
    rpc
  }
}

beforeEach(() => vi.resetModules())

it('loads session.ts first in a fresh module graph and /verbose focus runs the /focus handler', async () => {
  // session.ts and core.ts used to import each other; loading session.ts first left coreCommands unset.
  const { sessionCommands } = await import('../app/slash/commands/session.js')
  const { getUiState, resetUiState } = await import('../app/uiStore.js')

  resetUiState()
  const { ctx, rpc } = ctxFor({ focusView: false })

  sessionCommands.find(c => c.name === 'verbose')!.run('focus on', ctx, '/verbose focus on')

  expect(getUiState().focusView).toBe(true)
  expect(rpc).toHaveBeenCalledWith('config.set', { key: 'focus', session_id: 'owner', value: 'on' })
})

it('the listed entries are the display.ts commands the umbrellas route to', async () => {
  const display = await import('../app/slash/commands/display.js')
  const { coreCommands } = await import('../app/slash/commands/core.js')
  const { sessionCommands } = await import('../app/slash/commands/session.js')
  const byName = (name: string) => [...coreCommands, ...sessionCommands].find(c => c.name === name)!

  expect(byName('density')).toBe(display.densityCommand)
  expect(byName('details')).toBe(display.detailsCommand)
  expect(byName('focus')).toBe(display.focusCommand)
  expect(byName('battery')).toBe(display.batteryCommand)
  expect(byName('indicator')).toBe(display.indicatorCommand)

  const { getUiState, resetUiState } = await import('../app/uiStore.js')

  resetUiState()
  const { ctx, rpc } = ctxFor({ battery: false, statusBar: 'top' })

  byName('statusbar').run('battery on', ctx, '/statusbar battery on')

  expect(getUiState().battery).toBe(true)
  expect(rpc).toHaveBeenCalledWith('config.set', { key: 'battery', value: 'on' })
})
