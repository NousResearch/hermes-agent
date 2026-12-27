// The user's description of each saved SSH machine, in `<root>/gateway-connection-notes.json`: the twin of
// hermes_cli/machine_notes.py, which also keeps measured facts there (carried through untouched here). Not in
// gateway-connections.json, whose older writers drop the fields they do not know on every save.
import path from 'node:path'

import { readDoc, replaceDoc, withStoreLockSync } from './gateway-connections-store'

const NOTES_FILE = 'gateway-connection-notes.json'
const DESCRIPTION_MAX = 200

type Note = Record<string, unknown>
type NotesDoc = { machines?: Record<string, Note>; version?: number }

const describe = (value: unknown): string =>
  typeof value === 'string'
    ? Array.from(value.replace(/\s+/g, ' ').trim()).slice(0, DESCRIPTION_MAX).join('').trim()
    : ''

export function createMachineNotes(root: string) {
  const file = path.join(root, NOTES_FILE)

  const update = (id: string, change: (note: Note) => Note) =>
    withStoreLockSync(file, stillOurs => {
      const { corrupt, doc } = readDoc<NotesDoc>(file)
      const { [id]: note = {}, ...others } = doc?.machines ?? {}
      const next = change(note)
      const machines = Object.keys(next).length ? { ...others, [id]: next } : others

      if (JSON.stringify(next) !== JSON.stringify(note)) {
        replaceDoc(file, { machines, version: 1 }, corrupt, stillOurs)
      }
    })

  return {
    /** `{ description }` for a row that has one; unreadable notes are no notes. */
    of(row: { id: string; kind: string }): { description?: string } {
      try {
        const description = row.kind === 'ssh' && describe(readDoc<NotesDoc>(file).doc?.machines?.[row.id]?.description)

        return description ? { description } : {}
      } catch {
        return {}
      }
    },
    /** After a save: an edit without the field keeps the note; a new machine never inherits an old one's. */
    saved(input: { description?: unknown; id?: string }, row: { id: string; kind: string }): void {
      if (row.kind === 'ssh' && (input.description !== undefined || !input.id)) {
        const description = describe(input.description)

        update(row.id, ({ description: _old, ...note }) => ({
          ...(input.id ? note : {}),
          ...(description ? { description } : {})
        }))
      }
    },
    removed(id: string): void {
      update(id, () => ({}))
    }
  }
}
