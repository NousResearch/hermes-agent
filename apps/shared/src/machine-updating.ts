/**
 * The refusal Desktop's main process gives a dial to an SSH machine whose Hermes is being updated.
 *
 * It crosses IPC as text (invoke() keeps only an Error's message), so the sentence itself is the
 * identity: readable wherever it is shown raw, and matched back to the machine's name by the
 * surfaces that word it in the user's language.
 */
export function machineUpdatingMessage(machine: string): string {
  return `Hermes on “${machine.replace(/[“”]/g, '')}” is being updated. Its chats open again when the update finishes.`
}

const MACHINE_UPDATING = /Hermes on “([^”]+)” is being updated\./

/** The machine an error says is being updated, or null for any other error. */
export function updatingMachine(error: unknown): null | string {
  const message = typeof error === 'string' ? error : (error as { message?: unknown } | null | undefined)?.message

  return typeof message === 'string' ? (message.match(MACHINE_UPDATING)?.[1] ?? null) : null
}
