// The user's description of each saved SSH machine, and whether it was found to have no Hermes, in `<root>/gateway-connection-notes.json`: the twin of
// hermes_cli/machine_notes.py, which also keeps measured facts there (carried through untouched here). Not in
// gateway-connections.json, whose older writers drop the fields they do not know on every save.
import path from 'node:path'

import { readDoc, replaceDoc, withStoreLockSync } from './gateway-connections-store'

const NOTES_FILE = 'gateway-connection-notes.json'
const DESCRIPTION_MAX = 200

type Note = Record<string, unknown>
type Row = {
  agentExec?: boolean
  host?: string
  id: string
  kind: string
  port?: number
  remoteHermesPath?: string
  user?: string
}
type NotesDoc = { machines?: Record<string, Note>; version?: number }

const describe = (value: unknown): string =>
  typeof value === 'string'
    ? Array.from(value.replace(/\s+/g, ' ').trim()).slice(0, DESCRIPTION_MAX).join('').trim()
    : ''

/** The address a finding was made at (`ssh_target` in Python): it says nothing about another one. */
const sshTarget = (row: Row): string => `${row.user || ''}@${row.host || ''}:${row.port || 22}`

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
    /** What a row's note says of it: its description, and `agentToolsOnly` for a machine saved for agent
     *  tools that has no Hermes (an explicit Hermes path is the user saying it has). Unreadable notes are
     *  no notes. */
    of(row: Row): { agentToolsOnly?: true; description?: string } {
      try {
        const note = row.kind === 'ssh' ? readDoc<NotesDoc>(file).doc?.machines?.[row.id] : undefined
        const description = describe(note?.description)
        const toolsOnly = row.agentExec === true && !row.remoteHermesPath && note?.noHermesAt === sshTarget(row)

        return { ...(description ? { description } : {}), ...(toolsOnly ? { agentToolsOnly: true } : {}) }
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
    /** A look at the machine settled whether Hermes is on it. */
    notedHermes(row: Row, present: boolean): void {
      update(row.id, ({ noHermesAt: _old, ...note }) => (present ? note : { ...note, noHermesAt: sshTarget(row) }))
    },
    removed(id: string): void {
      update(id, () => ({}))
    }
  }
}
