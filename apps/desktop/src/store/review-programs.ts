// A Review pane write for a chat whose terminal backend is not known to be `local`. Git runs on the machine
// that holds the repository, so the repository's own programs (hook scripts, commands its git settings name) stay off
// there unless the user allows them for this one write. The write rejects with what it found, from Electron
// (electron/git-review-ops.ts) or the REST mirror (hermes_cli/web_git.py); the answer is never remembered,
// because an agent in the sandbox can edit those programs later.
import type { HermesReviewWriteOptions } from '@/global'
import { translateNow } from '@/i18n'
import { isDesktopFsRemoteMode } from '@/lib/desktop-fs'

import { ambientScope, confirm } from './confirm'
import { gitRefusalOf } from './worktree-low-disk'

const SHOWN_NAMES = 8

// The repository picks these names: one bounded line each, without control or direction characters.
function shownNames(value: unknown): string {
  const names = Array.isArray(value) ? value.map(name => String(name).replace(/[\p{C}\p{Z}]+/gu, ' ').slice(0, 80)) : []

  return [...names.slice(0, SHOWN_NAMES), ...(names.length > SHOWN_NAMES ? [`+${names.length - SHOWN_NAMES}`] : [])].join('\n')
}

async function askRepoPrograms(found: Record<string, unknown>): Promise<HermesReviewWriteOptions['programs']> {
  const scope = ambientScope()
  const hooks = shownNames(found.hooks)
  const settings = shownNames(found.settings)
  let answer: HermesReviewWriteOptions['programs']

  const run = await confirm({
    title: translateNow('statusStack.coding.repoProgramsTitle'),
    description: translateNow('statusStack.coding.repoProgramsBody', isDesktopFsRemoteMode(), !settings),
    details: [
      { label: 'git hooks', value: hooks },
      { label: 'git config', value: settings }
    ].filter(row => row.value),
    cancelByDefault: true,
    confirmLabel: translateNow('statusStack.coding.repoProgramsRun'),
    // Hooks can be switched off; a program named in git settings cannot.
    secondaryAction: settings
      ? undefined
      : { label: translateNow('statusStack.coding.repoProgramsSkip'), onClick: () => void (answer = 'skip') }
  })

  // A connection or profile switched meanwhile would send the answer to another machine.
  return ambientScope() === scope ? (run ? 'run' : answer) : undefined
}

/** Run *write* for *chat* (`reviewChat` in store/review.ts), asking the user first when it would run the
 *  repository's own programs. Null on Cancel. */
export async function withRepoPrograms<T>(
  chat: HermesReviewWriteOptions,
  write: (options: HermesReviewWriteOptions) => Promise<T>
): Promise<null | T> {
  let programs: HermesReviewWriteOptions['programs']

  for (;;) {
    try {
      return await write({ ...chat, programs })
    } catch (error) {
      const found = gitRefusalOf(error, 'review_programs')

      if (!found) {
        throw error
      }

      programs = await askRepoPrograms(found)

      if (!programs) {
        return null
      }
    }
  }
}
