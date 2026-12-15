import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useRef, useState } from 'react'

import { Codicon } from '@/components/ui/codicon'
import { DropdownMenuItem, DropdownMenuLabel, DropdownMenuSeparator } from '@/components/ui/dropdown-menu'
import { useI18n } from '@/i18n'
import type { ProjectCommandsCopy } from '@/i18n/types_project_commands'
import { type ProjectCommand, projectCommandWhere, worktreeName } from '@/lib/project-commands'
import { $currentCwd } from '@/store/session'

import {
  $projectCommandResults,
  type ProjectCommandResult,
  projectCommandResultKey,
  type ProjectCommandsState,
  readProjectCommands,
  reviewProjectCommands,
  runProjectCommand
} from './project-commands'
import { $defaultTerminalGateway, runsElsewhere } from './terminal-gateway'

const shortWhen = (at: number) => new Intl.DateTimeFormat(undefined, { dateStyle: 'short', timeStyle: 'short' }).format(at)

function lastRun(result: ProjectCommandResult | undefined, copy: ProjectCommandsCopy): string {
  if (!result) {
    return copy.neverRun
  }

  return result.code === 0
    ? copy.lastPassed(shortWhen(result.at))
    : copy.lastFailed(String(result.code ?? result.signal ?? '?'), shortWhen(result.at))
}

/** The session folder's project commands, when its shell would run on This device. `refresh`
 *  re-reads the file (the menu calls it on open, so an edit shows without a restart); a window
 *  focus re-reads too, so a file added since shows up without changing folders.
 *
 *  `cwd` is the folder the shown commands were read from, so a row runs where its commands came
 *  from. Only the newest read may land, and only while the session is still in its folder: a
 *  slow read for an earlier folder never replaces a newer one's commands. */
export function useProjectCommands(): { cwd: string; refresh: () => void; state: null | ProjectCommandsState } {
  const cwd = useStore($currentCwd)
  const gateway = useStore($defaultTerminalGateway)
  const source = runsElsewhere(gateway) ? '' : cwd
  const [shown, setShown] = useState<{ cwd: string; state: null | ProjectCommandsState }>({ cwd: '', state: null })
  const latest = useRef(0)

  const refresh = useCallback(() => {
    const request = ++latest.current

    if (!source) {
      setShown({ cwd: '', state: null })

      return
    }

    void readProjectCommands(source).then(state => {
      if (request === latest.current) {
        setShown({ cwd: source, state })
      }
    })
  }, [source])

  // A folder change re-runs this, whose read supersedes every one still in flight.
  useEffect(() => {
    refresh()
    window.addEventListener('focus', refresh)

    return () => window.removeEventListener('focus', refresh)
  }, [refresh])

  const current = shown.cwd === source && Boolean(source)

  return { cwd: current ? shown.cwd : '', refresh, state: current ? shown.state : null }
}

function CommandRow({ command, cwd, root }: { command: ProjectCommand; cwd: string; root: string }) {
  const { t } = useI18n()
  const copy = t.rightSidebar.projectCommands
  const result = useStore($projectCommandResults)[projectCommandResultKey(root, command.id)]
  const env = Object.keys(command.env)
  const failed = Boolean(result && result.code !== 0)

  return (
    <DropdownMenuItem
      data-project-command={command.id}
      onSelect={() => void runProjectCommand(cwd, command)}
    >
      <Codicon name="play" />
      <span className="flex min-w-0 flex-col">
        <span className="truncate">{command.label}</span>
        <span className="truncate text-(--ui-text-tertiary)" data-slot="project-command-where">
          {projectCommandWhere(root, command.cwd)}
          {env.length ? ` · ${env.join(', ')}` : ''}
        </span>
        <span
          className={failed ? 'truncate text-destructive' : 'truncate text-(--ui-text-tertiary)'}
          data-project-command-status={result ? (failed ? 'failed' : 'passed') : 'never'}
        >
          {lastRun(result, copy)}
        </span>
      </span>
    </DropdownMenuItem>
  )
}

/** Terminal menu section: the worktree's reviewed command presets. */
export function ProjectCommandItems({
  cwd,
  onReviewed,
  separated,
  state
}: {
  cwd: string
  onReviewed: () => void
  separated: boolean
  state: ProjectCommandsState
}) {
  const { t } = useI18n()
  const copy = t.rightSidebar.projectCommands
  const { file } = state
  const problem = file.error === 'too-large' ? copy.tooLarge : state.error ? copy.invalid : null

  return (
    <>
      {separated && <DropdownMenuSeparator />}
      <DropdownMenuLabel data-slot="project-commands-heading">{copy.heading(worktreeName(file.root))}</DropdownMenuLabel>
      {problem ? (
        <DropdownMenuItem data-slot="project-commands-problem" disabled>
          <Codicon name="warning" />
          {problem}
        </DropdownMenuItem>
      ) : (
        <>
          {state.trust !== 'trusted' && state.commands.length > 0 && (
            <DropdownMenuItem
              data-slot="project-commands-review"
              onSelect={() => void reviewProjectCommands(state).then(onReviewed)}
            >
              <Codicon name="shield" />
              {state.trust === 'changed' ? copy.reviewChanged : copy.review}
            </DropdownMenuItem>
          )}
          {state.commands.map(command => (
            <CommandRow command={command} cwd={cwd} key={command.id} root={file.root} />
          ))}
          {state.skipped > 0 && (
            <DropdownMenuItem data-slot="project-commands-skipped" disabled>
              <Codicon name="info" />
              {copy.skipped(state.skipped)}
            </DropdownMenuItem>
          )}
        </>
      )}
    </>
  )
}
