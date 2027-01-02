import { useEffect, useId } from 'react'

// Accounts, keys and custom endpoints are mounted side by side on an agent's page, each with its own form.
// Only that something is unsaved is shared here, never what was typed.
const unsaved = new Set<string>()

export const hasUnsavedProviderEdits = (): boolean => unsaved.size > 0

/** Says while this form holds something typed and not saved; ends with the form. */
export function useUnsavedProviderEdits(dirty: boolean): void {
  const id = useId()

  useEffect(() => {
    if (!dirty) {
      return
    }

    unsaved.add(id)

    return () => void unsaved.delete(id)
  }, [dirty, id])
}
