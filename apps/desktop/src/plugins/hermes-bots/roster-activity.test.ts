import { expect, it } from 'vitest'

import { rosterActivityMs } from './roster-pane-derivation'
import type { BotMeta, RosterRow } from './types'

const row = (patch: Partial<RosterRow>): RosterRow => ({ name: 'research', ...patch })

it('uses the newer of created and the fresher of the canonical chat and the newest visible session', () => {
  const meta = { research: { created: 5_000 } as BotMeta }

  expect(rosterActivityMs(row({}), meta)).toBe(5_000)
  expect(rosterActivityMs(row({ last_session: { last_active: 2 } }), meta)).toBe(5_000)
  expect(rosterActivityMs(row({ last_session: { last_active: 9 } }), meta)).toBe(9_000)
  expect(
    rosterActivityMs(row({ canonical_session: { last_active: 20 }, last_session: { last_active: 9 } }), meta)
  ).toBe(20_000)
  expect(rosterActivityMs(row({ ui_meta: { 'hermes-bots': { created: 8_000 } } }), {})).toBe(8_000)
  expect(rosterActivityMs(row({}), {})).toBe(0)
})
