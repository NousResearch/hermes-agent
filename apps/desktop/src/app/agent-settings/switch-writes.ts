import { queryClient } from '@/lib/query-client'
import { invalidateSlashCompletions } from '@/lib/slash-completion-cache'

interface SwitchRow {
  enabled: boolean
  name: string
  revoked?: string
}

/** The choice each switch follows: one object per click, claimed before anything is saved, so the newest wins. */
const choices = new Map<string, object>()

const switchId = (key: readonly unknown[], name: string) => JSON.stringify([key, name])

/** Whether `choice` is still the newest one for this switch. */
export const isLatestChoice = (key: readonly unknown[], name: string, choice: object) =>
  choices.get(switchId(key, name)) === choice

/** The last write of each list. The next one waits for it, so a click made during a write lands after it. */
const lastWrites = new Map<string, Promise<unknown>>()

function inTurn(key: readonly unknown[], write: () => Promise<unknown>): Promise<unknown> {
  const list = JSON.stringify(key)
  const turn = (lastWrites.get(list) ?? Promise.resolve()).then(write, write)
  lastWrites.set(list, turn)

  return turn
}

/** Optimistic enable state in the shared cache, undone on a failed write. */
function setEnabledInCache(key: readonly unknown[], names: ReadonlySet<string>, enabled: boolean) {
  queryClient.setQueryData<SwitchRow[]>(key, rows =>
    rows?.map(row => (names.has(row.name) && !row.revoked ? { ...row, enabled } : row))
  )
}

/** Save `enabled` for these switches, one after the other, skipping any that got a newer choice meanwhile.
 *  A failure puts back only what was not saved, along with the choice it had: that is what a Retry looks for. */
export async function saveSwitches(
  key: readonly unknown[],
  rows: readonly SwitchRow[],
  enabled: boolean,
  write: (name: string) => Promise<unknown>,
  choice: object = {}
): Promise<void> {
  const before = new Map(rows.map(row => [row.name, choices.get(switchId(key, row.name))]))
  const unsaved = new Set(before.keys())

  for (const name of unsaved) {
    choices.set(switchId(key, name), choice)
  }

  try {
    await queryClient.cancelQueries({ queryKey: key, exact: true })
    setEnabledInCache(key, new Set([...unsaved].filter(name => isLatestChoice(key, name, choice))), enabled)

    for (const { name } of rows) {
      await inTurn(key, async () => (isLatestChoice(key, name, choice) ? write(name) : undefined))
      unsaved.delete(name)
    }
  } catch (error) {
    const reverted = new Set([...unsaved].filter(name => isLatestChoice(key, name, choice)))

    for (const name of reverted) {
      choices.set(switchId(key, name), before.get(name) ?? {})
    }

    setEnabledInCache(key, reverted, !enabled)
    throw error
  } finally {
    invalidateSlashCompletions()
    void queryClient.invalidateQueries({ queryKey: key, exact: true })
  }
}
