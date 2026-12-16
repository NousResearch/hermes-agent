import { describe, expect, it } from 'vitest'

import { readGatewayStartBudgetMs } from './desktop-gateway-budget'
import { GATEWAY_STARTING_BUDGET_MS } from './local-gateway'

function read(lines: string[]) {
  const warned: string[] = []
  const logged: string[] = []

  const ms = readGatewayStartBudgetMs(lines.join('\n'), {
    log: (msg: string) => void logged.push(msg),
    warn: (msg: string) => void warned.push(msg)
  })

  return { ms, logged, warned }
}

describe('readGatewayStartBudgetMs', () => {
  it('reads the key in seconds from the desktop block only', () => {
    const { ms, logged, warned } = read([
      'terminal:',
      '  gateway_start_budget: 5',
      'desktop:',
      '  gateway_start_budget: 300   # slow cold start',
      'display:',
      '  gateway_start_budget: 9'
    ])

    expect(ms).toBe(300_000)
    expect(warned).toEqual([])
    expect(logged).toHaveLength(1)
  })

  it('reads a quoted value and stops at the next top-level key', () => {
    expect(read(['desktop:', "  gateway_start_budget: '240'", 'model:']).ms).toBe(240_000)
  })

  it('keeps the default and warns when the value is not whole seconds', () => {
    for (const value of ['5m', '1.5', '-1']) {
      const { ms, warned } = read(['desktop:', `  gateway_start_budget: ${value}`])

      expect(ms).toBe(GATEWAY_STARTING_BUDGET_MS)
      expect(warned).toHaveLength(1)
      expect(warned[0]).toContain('desktop.gateway_start_budget was ignored')
    }
  })

  it('takes 0 as the escape hatch that fails at the first starting answer', () => {
    const { ms, warned } = read(['desktop:', '  gateway_start_budget: 0'])

    expect(ms).toBe(0)
    expect(warned).toEqual([])
  })

  it('caps a huge value and treats an absent or empty key as the default without warning', () => {
    expect(read(['desktop:', '  gateway_start_budget: 999999']).ms).toBe(900_000)

    for (const lines of [['desktop:', '  gateway_start_budget:'], ['desktop:', '  ssh_path: x'], ['model: x'], []]) {
      const { ms, warned } = read(lines)

      expect(ms).toBe(GATEWAY_STARTING_BUDGET_MS)
      expect(warned).toEqual([])
    }
  })
})
