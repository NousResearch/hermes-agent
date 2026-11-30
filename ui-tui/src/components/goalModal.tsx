import { Box, Text, useInput } from '@hermes/ink'
import type { GoalSnapshot } from '@hermes/shared/gateway-events'
import { useStore } from '@nanostores/react'
import { useState } from 'react'

import { $goalSnapshot } from '../app/goalStatus.js'
import type { GatewayClient } from '../gatewayClient.js'
import type { Theme } from '../theme.js'

// The F8 goals overlay: the standing /goal's contract, criteria, gates and wait
// barrier, plus the typed controls. Session-local presentation only — `/goal`
// stays the text control surface, and the row above the dock stays the glance.

export type GoalModalTab = 'contract' | 'criteria' | 'gates' | 'wait'

export interface GoalRow {
  label: string
  value: string
  status?: 'exhausted' | 'failing' | 'passing' | 'untested'
}

const CONTRACT_LABELS: Record<string, string> = {
  boundaries: 'boundaries',
  constraints: 'constraints',
  outcome: 'outcome',
  stop_when: 'stop when',
  verification: 'verification'
}

const CONTRACT_ORDER = ['outcome', 'verification', 'constraints', 'boundaries', 'stop_when'] as const

const TAB_ORDER: readonly GoalModalTab[] = ['contract', 'criteria', 'gates', 'wait']

export function nextGoalTab(tab: GoalModalTab): GoalModalTab {
  return TAB_ORDER[(TAB_ORDER.indexOf(tab) + 1) % TAB_ORDER.length]
}

export function prevGoalTab(tab: GoalModalTab): GoalModalTab {
  return TAB_ORDER[(TAB_ORDER.indexOf(tab) - 1 + TAB_ORDER.length) % TAB_ORDER.length]
}

export function gateRowStatus(gate: GoalSnapshot['gates'][number]): NonNullable<GoalRow['status']> {
  if (gate.last_exit_code === 0) {
    return 'passing'
  }

  if (gate.last_exit_code == null) {
    return 'untested'
  }

  return gate.attempts >= gate.max_retries ? 'exhausted' : 'failing'
}

function barrierText(wait: NonNullable<GoalSnapshot['wait_barrier']>): string {
  if (wait.type === 'until') {
    const left = Math.max(0, Math.round(wait.until_at - Date.now() / 1000))

    return `until ${new Date(wait.until_at * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })} (${left}s left)`
  }

  return `on ${wait.type} ${wait.target}`
}

/** Structured rows for one tab. Empty contract → one placeholder row, so the
 * overlay always says something actionable. */
export function goalRows(goal: GoalSnapshot, tab: GoalModalTab): { kind: GoalModalTab; rows: GoalRow[] } {
  if (tab === 'criteria') {
    return {
      kind: tab,
      rows: goal.subgoals.length
        ? goal.subgoals.map((text, i) => ({ label: `${i + 1}.`, value: text }))
        : [{ label: '', value: 'no criteria — /subgoal <text> adds one mid-loop' }]
    }
  }

  if (tab === 'gates') {
    return {
      kind: tab,
      rows: goal.gates.length
        ? goal.gates.map(gate => ({
            label: '$',
            status: gateRowStatus(gate),
            value: `${gate.command} — ${gate.attempts}/${gate.max_retries} attempts, ${gate.timeout_seconds}s timeout${gate.last_exit_code != null ? `, exit ${gate.last_exit_code}` : ''}`
          }))
        : [{ label: '', value: 'no gates — /goal gate add <command> must pass before done' }]
    }
  }

  if (tab === 'wait') {
    if (goal.wait_barrier) {
      const reason = goal.wait_barrier.reason ? ` — ${goal.wait_barrier.reason}` : ''

      return { kind: tab, rows: [{ label: '⏳', value: `waiting ${barrierText(goal.wait_barrier)}${reason}` }] }
    }

    return { kind: tab, rows: [{ label: '', value: 'not waiting — the goal loop runs' }] }
  }

  const contract = goal.contract ?? {}

  const fields = CONTRACT_ORDER
    .map(key => ({ key, value: (contract as Record<string, string>)[key] ?? '' }))
    .filter(entry => entry.value.trim())

  return {
    kind: tab,
    rows: fields.length
      ? fields.map(entry => ({ label: CONTRACT_LABELS[entry.key], value: entry.value }))
      : [{ label: '', value: 'no contract — /goal draft <objective> writes one' }]
  }
}

function goalGlyph(goal: GoalSnapshot): string {
  if (goal.status === 'paused') {
    return '⏸'
  }

  if (goal.wait_barrier) {
    return '⏳'
  }

  if (goal.status === 'done') {
    return '✓'
  }

  return '⊙'
}

function goalStateLabel(goal: GoalSnapshot): string {
  if (goal.status === 'paused') {
    return 'paused'
  }

  if (goal.status === 'done') {
    return 'done'
  }

  return goal.wait_barrier ? 'parked' : 'active'
}

/** Pure view over one goal snapshot — the interactive chrome (keys, RPCs) lives
 * in `GoalModal`; this is what the tests paint. */
export function GoalModalView({
  cols,
  goal,
  tab,
  t
}: {
  cols: number
  goal: GoalSnapshot
  tab: GoalModalTab
  t: Theme
}) {
  const { rows } = goalRows(goal, tab)
  const glyph = goalGlyph(goal)
  const width = Math.max(30, cols - 6)

  const tabStrip = TAB_ORDER.map(candidate =>
    candidate === tab ? `[${candidate}]` : ` ${candidate} `
  ).join(' ')

  return (
    <Box flexDirection="column" width={width}>
      <Text color={glyph === '⊙' ? t.color.accent : t.color.warn}>
        {`${glyph} goal · ${goalStateLabel(goal)} · ${goal.turns_used}/${goal.max_turns} turns`}
      </Text>
      <Text color={t.color.text}>{goal.title}</Text>
      {goal.status === 'paused' && goal.paused_reason ? <Text color={t.color.warn}>{`reason: ${goal.paused_reason}`}</Text> : null}
      <Text color={t.color.muted}>{tabStrip}</Text>
      <Box flexDirection="column" marginTop={1}>
        {rows.map((row, i) => (
          <Text color={row.status === 'failing' || row.status === 'exhausted' ? t.color.warn : t.color.text} key={i}>
            {`${row.label ? `${row.label} ` : ''}${row.value}${row.status ? ` [${row.status}]` : ''}`}
          </Text>
        ))}
      </Box>
    </Box>
  )
}


/** The interactive F8 overlay. Reads the live snapshot the app already hydrates
 * (`session.control.read` on attach + every `session.control.update`), and sends
 * the typed control actions; criteria/gates addition stays with the slash
 * commands the overlay names, exactly like the composer's goal card. */
export function GoalModal({
  cols,
  gw,
  maxWidth,
  onClose,
  sessionId,
  t
}: {
  cols: number
  gw: GatewayClient
  maxWidth?: number
  onClose: () => void
  sessionId: null | string
  t: Theme
}) {
  const snapshot = useStore($goalSnapshot)
  const goal = snapshot.sid === sessionId ? snapshot.goal : null
  const [tab, setTab] = useState<GoalModalTab>('contract')
  const [err, setErr] = useState('')
  const width = Math.max(30, Math.min(maxWidth ?? cols, cols))

  useInput((ch, key) => {
    if (key.escape || ch === 'q' || (key.ctrl && ch.toLowerCase() === 'c')) {
      return onClose()
    }

    if (key.tab || key.rightArrow) {
      return setTab(prev => nextGoalTab(prev))
    }

    if (key.leftArrow) {
      return setTab(prev => prevGoalTab(prev))
    }

    if (!goal) {
      return
    }

    const act = async (action: string) => {
      setErr('')

      try {
        await gw.request('session.control', { session_id: sessionId, action, args: {} })
      } catch (error: unknown) {
        setErr(error instanceof Error ? error.message : String(error))
      }
    }

    if (ch === 'p') {
      return void act(goal.status === 'paused' ? 'goal.resume' : 'goal.pause')
    }

    if (ch === 'c') {
      return void act('goal.clear')
    }

    if (ch === 'u' && goal.wait_barrier) {
      return void act('goal.unwait')
    }
  })

  if (!goal) {
    return (
      <Box flexDirection="column">
        <Text color={t.color.muted}>{'no active goal — set one with /goal <objective>'}</Text>
        <Text color={t.color.muted}>esc close</Text>
      </Box>
    )
  }

  return (
    <Box flexDirection="column">
      <GoalModalView cols={cols} goal={goal} t={t} tab={tab} />
      {err ? <Text color={t.color.warn}>{err}</Text> : null}
      <Text color={t.color.muted}>
        {goal.status === 'paused' ? 'p resume' : 'p pause'} · c clear{goal.wait_barrier ? ' · u un-wait' : ''} · tab switch · esc close
      </Text>
    </Box>
  )
}


