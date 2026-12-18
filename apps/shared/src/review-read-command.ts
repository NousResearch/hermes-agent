// The exact read-only git command an agent runs to see a pinned review range. Built from what the
// owning machine's backend reported for this range on an explicit "Ask the agent to review": the
// repository path, both object ids, and, only when an end is a turn snapshot the repository does not
// hold, the private snapshot store's objects directory. That directory is named for one command as
// a read-only alternate (GIT_ALTERNATE_OBJECT_DIRECTORIES: git reads objects from it and never
// writes there); no file contents or credentials are carried. POSIX shell syntax; the variable is
// named in the request, so another shell can set it the same way.

export interface ReviewReadAccess {
  base: string
  cwd: string
  head: string
  /** Private snapshot store objects directory; null when both ends are in the repository. */
  objects: null | string
}

/** Single-quote one word for a POSIX shell (embedded `'` closes, escapes and reopens). */
export const shellQuote = (word: string): string => `'${word.replace(/'/g, `'\\''`)}'`

/** Never runs repository-configured diff programs, never refreshes the index or takes its lock. */
const READ_ONLY_DIFF = ['--no-optional-locks', 'diff', '--no-ext-diff', '--no-textconv']

export function reviewReadCommand({ base, cwd, head, objects }: ReviewReadAccess): string {
  const git = ['git', '-C', shellQuote(cwd), ...READ_ONLY_DIFF, base, head].join(' ')

  return objects ? `GIT_ALTERNATE_OBJECT_DIRECTORIES=${shellQuote(objects)} ${git}` : git
}
