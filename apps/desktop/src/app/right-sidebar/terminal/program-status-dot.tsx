import { useStore } from '@nanostores/react'
import type { ReactNode } from 'react'

import { sessionDotClassName } from '@/app/chat/session-status-dot'
import { Codicon } from '@/components/ui/codicon'
import { type Translations, useI18n } from '@/i18n'
import { Terminal } from '@/lib/icons'
import { cn } from '@/lib/utils'

import {
  $terminalProgramStatus,
  loudestProgramStatus,
  type ProgramStatusSummary,
  summarizeProgramStatus
} from './program-status'

// The chat sidebar's dot language, so "waiting for you" is the same amber
// everywhere: amber = blocked, accent = working, success = finished unseen.
const DOT: Record<ProgramStatusSummary['state'], string> = {
  blocked: sessionDotClassName('needs-input'),
  done: sessionDotClassName('unread'),
  error: 'size-1.5 rounded-full bg-destructive',
  working: sessionDotClassName('working')
}

/** One line for the tab tooltip / status bar: the state in plain words, then the program's own message. */
export function programStatusLabel(summary: ProgramStatusSummary, t: Translations): string {
  const r = t.rightSidebar
  const blocked = { auth: r.terminalStatusAuth, permission: r.terminalStatusPermission, question: r.terminalStatusQuestion }

  const state = {
    blocked: summary.kind ? blocked[summary.kind] : r.terminalStatusBlocked,
    done: t.common.done,
    error: t.common.failed,
    working: summary.progress === undefined ? r.terminalStatusWorking : `${r.terminalStatusWorking} ${summary.progress}%`
  }[summary.state]

  const head = summary.app ? `${summary.app}: ${state}` : state

  return summary.msg ? `${head} — ${summary.msg}` : head
}

export function useTerminalProgramStatus(id: string): ProgramStatusSummary | null {
  return summarizeProgramStatus(useStore($terminalProgramStatus)[id])
}

/** The Terminal pane's tab title: the loudest tab's dot follows the word, so a
 *  terminal stacked behind another panel tab still says it is waiting on you. */
export function TerminalPaneTabTitle({ children }: { children: ReactNode }) {
  const loudest = loudestProgramStatus(useStore($terminalProgramStatus))

  return (
    <span className="inline-flex items-center gap-1.5">
      {children}
      <TerminalProgramStatusDot summary={loudest} />
    </span>
  )
}

/** The Terminal pane's tab icon in the redesigned shell, where an inactive tab
 *  folds to its icon alone: the dot rides on the glyph. */
export function TerminalPaneTabLead() {
  const loudest = loudestProgramStatus(useStore($terminalProgramStatus))

  return (
    <span className="relative inline-grid place-items-center">
      <Codicon name="terminal" size="0.8125rem" />
      <TerminalProgramStatusDot className="absolute -right-1 -top-0.5" summary={loudest} />
    </span>
  )
}

/** The status bar's terminal toggle glyph. While the pane is hidden its tabs are
 *  too, so the loudest tab's dot rides on the toggle instead. */
export function TerminalToggleIcon({ showing }: { showing: boolean }) {
  const loudest = loudestProgramStatus(useStore($terminalProgramStatus))

  return (
    <span className="relative grid place-items-center">
      <Terminal className="size-3.5" />
      {!showing && <TerminalProgramStatusDot className="absolute -right-1 -top-1" summary={loudest} />}
    </span>
  )
}

export function TerminalProgramStatusDot({
  className,
  summary
}: {
  className?: string
  summary: ProgramStatusSummary | null
}) {
  const { t } = useI18n()

  if (!summary) {
    return null
  }

  return (
    <span
      aria-label={programStatusLabel(summary, t)}
      className={cn('pointer-events-none shrink-0', DOT[summary.state], className)}
      data-program-status={summary.state}
      role="status"
    />
  )
}
