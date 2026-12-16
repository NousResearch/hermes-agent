import { billingCommands } from './commands/billing.js'
import { coreCommands } from './commands/core.js'
import { debugCommands } from './commands/debug.js'
import { handoffCommands } from './commands/handoff.js'
import { opsCommands } from './commands/ops.js'
import { sessionCommands } from './commands/session.js'
import { setupCommands } from './commands/setup.js'
import { wakeCommands } from './commands/wake.js'
import type { SlashCommand } from './types.js'

// /billing runs the topup and subscription handlers (commands/billing.ts); their old bare names
// (/topup, /subscription, /upgrade) are retired, so they are not in this table.
export const SLASH_COMMANDS: SlashCommand[] = [
  ...coreCommands,
  ...billingCommands,
  ...sessionCommands,
  ...handoffCommands,
  ...opsCommands,
  ...wakeCommands,
  ...setupCommands,
  ...debugCommands
]

/** Command names treat `_` and `-` as one character (hyphen is canonical), case-insensitively. */
export const normalizeSlashName = (name: string) => name.toLowerCase().replaceAll('_', '-')

const byName = new Map<string, SlashCommand>(
  SLASH_COMMANDS.flatMap(cmd =>
    [cmd.name, ...(cmd.aliases ?? [])].map(name => [normalizeSlashName(name), cmd] as const)
  )
)

export const findSlashCommand = (name: string) => byName.get(normalizeSlashName(name))
