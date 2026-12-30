/** Values shown before the gateway answered them, per key. A refusal takes back only its own value, so what is
 *  left is always the last one nobody refused, whatever order the edits came from. */
export class UnansweredValues {
  private readonly lists = new Map<string, { value: string }[]>()

  /** `before` is what the key falls back to once every value on it was refused. */
  add(key: string, before: string, value: string) {
    const entry = { value }
    const list = this.lists.get(key) ?? [{ value: before }]
    this.lists.set(key, [...list, entry])

    /** The value now in force, and whether this edit was the newest. Undefined once a later answer or an
     *  outright choice settled the key without it. */
    const settle = (keep: (list: { value: string }[], at: number) => { value: string }[]) => {
      const current = this.lists.get(key) ?? []
      const at = current.indexOf(entry)

      if (at < 0) {
        return undefined
      }

      const left = keep(current, at)

      if (left.length > 1) {
        this.lists.set(key, left)
      } else {
        this.lists.delete(key)
      }

      return { newest: at === current.length - 1, value: left.at(-1)!.value }
    }

    return {
      /** Nothing before an accepted value can come back. `accepted` is what the gateway says it set. */
      accept: (accepted = value) => {
        entry.value = accepted

        return settle((current, at) => current.slice(at))
      },
      refuse: () => settle((current, at) => current.toSpliced(at, 1))
    }
  }

  /** An outright choice: answers still on their way no longer matter. */
  forget(key: string): void {
    this.lists.delete(key)
  }
}
