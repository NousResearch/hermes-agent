import { Profiler, type ProfilerOnRenderCallback, type ReactNode } from 'react'

import { $terminalTakeover, setTerminalTakeover } from '@/app/right-sidebar/store'
import { writeAgentTerminalChunk } from '@/app/right-sidebar/terminal/agent-terminal-stream'
import { readActiveTerminal, setActiveTerminalId, type TerminalReadOptions } from '@/app/right-sidebar/terminal/buffer'
import {
  $activeTerminalId,
  $terminals,
  createTerminal,
  ensureAgentTerminal,
  selectTerminal,
  type TerminalEntry
} from '@/app/right-sidebar/terminal/terminals'
import { isTargetSessionBusy } from '@/app/session/hooks/use-prompt-actions/utils'
import { $repoStatusByCwd } from '@/store/coding-status'
import { $focusedAgentProfile } from '@/store/focused-agent'
import { $gateway } from '@/store/gateway'
import { reconnectGateway } from '@/store/gateway-reconnect'
import { $reviewOpen, closeReview, openReviewFor } from '@/store/review'
import {
  $activeSessionId,
  $currentCwd,
  $freshDraftKey,
  $messages,
  $sessionsLoading,
  setBusy,
  setCurrentCwdTransient,
  setMessages
} from '@/store/session'
import { $sessionStates, $workingSessionIds } from '@/store/session-states'

type Sample = {
  id: string
  phase: string
  actualDuration: number
  baseDuration: number
  startTime: number
  commitTime: number
}

type SyntheticDriverHandle = { stop: () => void }

declare global {
  interface Window {
    __PERF_PROBE__?: {
      samples: Sample[]
      enabled: boolean
      clear: () => void
      summary: () => Record<string, { count: number; total: number; max: number; p50: number; p95: number }>
    }
    __PERF_DRIVE__?: {
      /** Inject an assistant message and grow it by `chunk` every `intervalMs`. Returns a stop handle. */
      stream: (opts?: { chunk?: string; intervalMs?: number; totalTokens?: number }) => SyntheticDriverHandle
      /**
       * Replace the transcript with `turns` synthetic user/assistant pairs of
       * realistic mixed markdown, then resolve with the ms elapsed from the
       * `setMessages` commit to the second animation frame (a mount+paint
       * proxy). Used by the `transcript` perf scenario. `reset()` restores.
       */
      loadTranscript: (turns?: number) => Promise<number>
      /**
       * Whether the active gateway socket is open. The perf harness waits on
       * this before measuring so background reconnect churn (a booting/absent
       * backend) doesn't contaminate frame-pacing numbers.
       */
      connected: () => boolean
      /** Mount files + multiple xterms for the synthetic right-pane scenario. */
      /** `open: false` seeds the terminals closed, so a caller can time the open itself. */
      rightPaneSetup: (opts: { cwd: string; open?: boolean; terminals?: number }) => {
        /** The last agent terminal's process id (kept for existing callers). */
        procId: string
        /** Every agent terminal's process id, in tab order. */
        procIds: string[]
        terminalIds: string[]
      }
      rightPaneGit: (path: string, kind?: 'added' | 'conflicted' | 'modified') => void
      rightPaneReset: () => void
      rightPaneSelect: (id: string) => void
      rightPaneWrite: (procId: string, chunk: string) => void
      reset: () => void
      snapshotMsgs: () => number
      /** Key rotated by New chat. The nav harness waits for it to change. */
      freshDraftKey: () => string
      // Read/act on the live app for the timing scenarios (first-progress, busy-workspace). They run in a
      // production perf build too, where the renderer loads from file:// and `/src/...` modules cannot be
      // imported from the page; this module is in that build only when VITE_PERF_PROBE=1 (main.tsx).
      /** Whether the session list is still loading its first page. */
      sessionsLoading: () => boolean
      /** Every session mid-turn (the input of Electron's quit guard). */
      workingSessions: () => string[]
      /** The gateway session of the chat in front (`prompt.submit`'s `session_id` for a send from it). */
      activeSession: () => null | string
      /** Whether that gateway session is mid-turn, wherever it is shown (the send guard's per-session read). */
      sessionBusy: (sessionId: string) => boolean
      /** Call `listener` whenever `activeSession()` or any `sessionBusy()` may have changed; returns the unsubscribe. */
      onSessionChange: (listener: () => void) => () => void
      /**
       * The messages of the turn the chat in front started with send `submissionId` (its user message, live
       * `user-<id>` or stored with that submission id), up to the next user message: each assistant message's
       * id and its parts' kinds, no text. Null when the chat in front holds no such send.
       */
      turnParts: (submissionId: string) => null | { id: string; parts: { kind: 'other' | 'text' | 'tool'; empty: boolean }[] }[]
      /** Re-dial the gateway the way the Reconnect action does. */
      reconnect: (opts?: { forceRevalidate?: boolean }) => Promise<void>
      /** The text each terminal in `ids` holds (null where none is mounted); `activeAfter` is selected again. */
      readTerminals: (ids: string[], opts: TerminalReadOptions, activeAfter: null | string) => (null | string)[]
      /** The profile of the agent in front. */
      focusedAgentProfile: () => null | string
      /** Point the chat at `cwd` without persisting it (as rightPaneSetup does). */
      setCwd: (cwd: string) => void
      reviewClose: () => void
      /** Open the review the way ⌘G does (`openReviewFor(null)`). */
      reviewOpenFor: (requester: null | string) => void
      reviewOpen: () => boolean
    }
  }
}

if (typeof window !== 'undefined' && !window.__PERF_PROBE__) {
  const samples: Sample[] = []
  window.__PERF_PROBE__ = {
    samples,
    enabled: false,
    clear: () => {
      samples.length = 0
    },
    summary: () => {
      const byId = new Map<string, number[]>()

      for (const s of samples) {
        const k = `${s.id}:${s.phase}`
        const arr = byId.get(k) ?? []
        arr.push(s.actualDuration)
        byId.set(k, arr)
      }

      const out: Record<string, { count: number; total: number; max: number; p50: number; p95: number }> = {}

      for (const [k, arr] of byId) {
        arr.sort((a, b) => a - b)
        const total = arr.reduce((a, b) => a + b, 0)
        out[k] = {
          count: arr.length,
          total: Math.round(total * 100) / 100,
          max: Math.round(arr[arr.length - 1] * 100) / 100,
          p50: Math.round(arr[Math.floor(arr.length * 0.5)] * 100) / 100,
          p95: Math.round(arr[Math.floor(arr.length * 0.95)] * 100) / 100
        }
      }

      return out
    }
  }
}

const onRender: ProfilerOnRenderCallback = (id, phase, actualDuration, baseDuration, startTime, commitTime) => {
  const probe = typeof window !== 'undefined' ? window.__PERF_PROBE__ : undefined

  if (!probe || !probe.enabled) {
    return
  }

  probe.samples.push({ id, phase, actualDuration, baseDuration, startTime, commitTime })

  if (probe.samples.length > 5000) {
    probe.samples.splice(0, probe.samples.length - 5000)
  }
}

if (typeof window !== 'undefined' && !window.__PERF_DRIVE__) {
  // Synthetic stream driver — pushes tokens through the live $messages atom so the
  // assistant-ui runtime + react tree sees them exactly as a real LLM stream would.
  // Driven by the perf harness (scripts/perf/) when no live LLM credit is available.
  let baseline: ReturnType<typeof $messages.get> | null = null
  let activeHandle: SyntheticDriverHandle | null = null

  let rightPaneBaseline: null | {
    activeTerminalId: null | string
    cwd: string
    repoStatusByCwd: ReturnType<typeof $repoStatusByCwd.get>
    takeover: boolean
    terminals: readonly TerminalEntry[]
  } = null

  const stop = () => {
    activeHandle = null
    setBusy(false)
  }

  const resetRightPane = () => {
    if (!rightPaneBaseline) {
      return
    }

    setTerminalTakeover(rightPaneBaseline.takeover)
    $terminals.set(rightPaneBaseline.terminals)
    $activeTerminalId.set(rightPaneBaseline.activeTerminalId)
    $repoStatusByCwd.set(rightPaneBaseline.repoStatusByCwd)
    setCurrentCwdTransient(rightPaneBaseline.cwd)
    rightPaneBaseline = null
  }

  // One synthetic turn's worth of mixed markdown — prose, a list, a fenced
  // code block, inline code, a link, and a short table — so a loaded transcript
  // exercises the same render cost (Streamdown blocks, code cards) a real one
  // would. Kept deterministic (seeded by index) so runs are comparable.
  const syntheticTurn = (i: number): ReturnType<typeof $messages.get> => {
    const user = {
      id: `perf-u-${i}`,
      role: 'user' as const,
      parts: [
        { type: 'text' as const, text: `Question ${i}: how does the widget in module ${i} handle back-pressure?` }
      ],
      timestamp: Date.now()
    }

    const assistant = {
      id: `perf-a-${i}`,
      role: 'assistant' as const,
      parts: [
        {
          type: 'text' as const,
          text: [
            `## Answer ${i}`,
            '',
            `The widget buffers writes and applies a bounded queue. Key points for module \`${i}\`:`,
            '',
            '- It coalesces bursts into a single flush.',
            '- Back-pressure propagates via a `Promise` that resolves on drain.',
            '- See [the design note](https://example.com/design) for the state machine.',
            '',
            '```ts',
            `function flush${i}(items: number[]) {`,
            '  return items.reduce((a, b) => a + b, 0)',
            '}',
            '```',
            '',
            '| stage | cost |',
            '|---|---|',
            '| enqueue | O(1) |',
            '| flush | O(n) |',
            ''
          ].join('\n')
        }
      ],
      timestamp: Date.now(),
      pending: false
    }

    return [user, assistant]
  }

  window.__PERF_DRIVE__ = {
    snapshotMsgs: () => $messages.get().length,
    freshDraftKey: () => $freshDraftKey.get(),
    sessionsLoading: () => $sessionsLoading.get(),
    workingSessions: () => [...$workingSessionIds.get()],
    activeSession: () => $activeSessionId.get(),
    sessionBusy: sessionId => isTargetSessionBusy($sessionStates.get(), sessionId, false),
    turnParts: submissionId => {
      const messages = $messages.get()

      const start = messages.findIndex(
        m =>
          m.role === 'user' &&
          (m.id === `user-${submissionId}` || m.submissionId === submissionId || Boolean(m.submissionIds?.includes(submissionId)))
      )

      if (start < 0) {
        return null
      }

      const end = messages.findIndex((m, i) => i > start && m.role === 'user')

      return messages
        .slice(start + 1, end < 0 ? undefined : end)
        .filter(m => m.role === 'assistant')
        .map(m => ({
          id: m.id,
          parts: m.parts.map(part => ({
            kind: part.type === 'text' ? ('text' as const) : part.type === 'tool-call' ? ('tool' as const) : ('other' as const),
            empty: part.type !== 'text' || !part.text.trim()
          }))
        }))
    },
    onSessionChange: listener => {
      const offStates = $sessionStates.listen(() => listener())
      const offActive = $activeSessionId.listen(() => listener())

      return () => {
        offStates()
        offActive()
      }
    },
    reconnect: opts => reconnectGateway(opts),
    readTerminals: (ids, opts, activeAfter) => {
      const texts = ids.map(id => {
        setActiveTerminalId(id)

        return readActiveTerminal(opts)?.text ?? null
      })

      setActiveTerminalId(activeAfter)

      return texts
    },
    focusedAgentProfile: () => $focusedAgentProfile.get() || null,
    setCwd: cwd => setCurrentCwdTransient(cwd),
    reviewClose: closeReview,
    reviewOpenFor: openReviewFor,
    reviewOpen: () => $reviewOpen.get() === true,
    connected: () => {
      try {
        return $gateway.get()?.connectionState === 'open'
      } catch {
        return false
      }
    },
    rightPaneGit: (path, kind = 'modified') => {
      const file = {
        conflicted: kind === 'conflicted',
        path,
        staged: false,
        unstaged: kind === 'modified',
        untracked: kind === 'added'
      }

      const cwd = $currentCwd.get().trim()
      $repoStatusByCwd.set({
        ...$repoStatusByCwd.get(),
        [cwd]: {
          added: 0,
          ahead: 0,
          behind: 0,
          branch: 'perf',
          changed: 1,
          conflicted: kind === 'conflicted' ? 1 : 0,
          defaultBranch: 'main',
          detached: false,
          files: [file],
          removed: 0,
          staged: 0,
          unstaged: kind === 'modified' ? 1 : 0,
          untracked: kind === 'added' ? 1 : 0
        }
      })
    },
    rightPaneReset: resetRightPane,
    rightPaneSelect: selectTerminal,
    rightPaneSetup: ({ cwd, open = true, terminals = 3 }) => {
      resetRightPane()
      rightPaneBaseline = {
        activeTerminalId: $activeTerminalId.get(),
        cwd: $currentCwd.get(),
        repoStatusByCwd: $repoStatusByCwd.get(),
        takeover: $terminalTakeover.get(),
        terminals: $terminals.get()
      }

      setCurrentCwdTransient(cwd)
      const terminalIds = [createTerminal(cwd)]
      const procIds: string[] = []

      for (let index = 1; index < Math.max(1, terminals); index += 1) {
        const procId = `right-pane-perf-${Date.now()}-${index}`
        const id = ensureAgentTerminal(procId, `perf output ${index}`)

        if (id) {
          procIds.push(procId)
          terminalIds.push(id)
        }
      }

      const procId = procIds.at(-1) ?? ''

      if (procId) {
        selectTerminal(terminalIds.at(-1) ?? terminalIds[0])
      }

      // ensureAgentTerminal opens the terminal too: set the final state last.
      setTerminalTakeover(open)

      return { procId, procIds, terminalIds }
    },
    rightPaneWrite: (procId, chunk) => writeAgentTerminalChunk(procId, chunk),
    loadTranscript: (turns = 200) => {
      if (!baseline) {
        baseline = $messages.get()
      }

      const next: ReturnType<typeof $messages.get> = []

      for (let i = 0; i < turns; i += 1) {
        next.push(...syntheticTurn(i))
      }

      const t0 = performance.now()
      setMessages(next)

      return new Promise<number>(resolve => {
        requestAnimationFrame(() => {
          requestAnimationFrame(() => {
            resolve(performance.now() - t0)
          })
        })
      })
    },
    reset: () => {
      activeHandle?.stop()
      resetRightPane()

      if (baseline) {
        setMessages(baseline)
      }

      baseline = null
      setBusy(false)
    },
    stream: ({
      chunk = 'word ',
      intervalMs = 16,
      totalTokens = 400,
      // Mimic `use-message-stream.scheduleDeltaFlush` — batch token deltas
      // into at-most one $messages update every `flushMinMs` ms, exactly as
      // the real gateway path does. With this on, the synthetic harness's
      // numbers actually reflect what a real LLM stream of the same token
      // rate would feel like. Set to 0 to bypass and apply every token
      // immediately (worst-case).
      flushMinMs = 0
    }: { chunk?: string; intervalMs?: number; totalTokens?: number; flushMinMs?: number } = {}) => {
      activeHandle?.stop()
      const current = $messages.get()

      if (!baseline) {
        baseline = current
      }

      const msgId = `synthetic-${Date.now()}`
      // Seed an empty assistant message — assistant-ui will see it grow.
      setMessages([
        ...current,
        {
          id: msgId,
          role: 'assistant',
          parts: [{ type: 'text', text: '' }],
          timestamp: Date.now(),
          pending: true
        }
      ])
      setBusy(true)

      let pushed = 0
      let pendingDelta = ''
      let lastFlushAt = 0
      let timer: ReturnType<typeof setTimeout> | null = null
      let flushHandle: number | null = null

      const applyDelta = (delta: string) => {
        if (!delta) {
          return
        }

        setMessages(prev =>
          prev.map(m => {
            if (m.id !== msgId) {
              return m
            }

            const head = m.parts.slice(0, -1)
            const last = m.parts.at(-1)
            const lastText = last && last.type === 'text' ? last.text : ''

            return {
              ...m,
              parts: [...head, { type: 'text', text: lastText + delta }]
            }
          })
        )
      }

      const flushNow = () => {
        flushHandle = null
        lastFlushAt = performance.now()
        const delta = pendingDelta
        pendingDelta = ''
        applyDelta(delta)
      }

      const scheduleFlush = () => {
        if (flushHandle !== null) {
          return
        }

        if (flushMinMs <= 0) {
          flushNow()

          return
        }

        const since = performance.now() - lastFlushAt
        const wait = Math.max(0, flushMinMs - since)
        flushHandle =
          wait <= 0 && typeof requestAnimationFrame === 'function'
            ? requestAnimationFrame(flushNow)
            : (setTimeout(flushNow, wait) as unknown as number)
      }

      const handle: SyntheticDriverHandle = {
        stop: () => {
          if (timer) {
            clearTimeout(timer)
          }

          timer = null

          if (flushHandle !== null) {
            clearTimeout(flushHandle)
            cancelAnimationFrame?.(flushHandle)
          }

          flushHandle = null

          if (pendingDelta) {
            applyDelta(pendingDelta)
            pendingDelta = ''
          }

          activeHandle = null
          // Mark message finalized.
          setMessages(prev => prev.map(m => (m.id === msgId ? { ...m, pending: false } : m)))
          setBusy(false)
        }
      }

      activeHandle = handle

      const tick = () => {
        if (activeHandle !== handle) {
          return
        }

        if (pushed >= totalTokens) {
          if (pendingDelta) {
            flushNow()
          }

          handle.stop()

          return
        }

        pushed += 1

        if (flushMinMs > 0) {
          pendingDelta += chunk
          scheduleFlush()
        } else {
          applyDelta(chunk)
        }

        timer = setTimeout(tick, intervalMs)
      }

      timer = setTimeout(tick, intervalMs)

      return handle
    }
  }

  // Suppress dead-import warning.
  void stop
}

export function PerfProbe({ id, children }: { id: string; children: ReactNode }) {
  return (
    <Profiler id={id} onRender={onRender}>
      {children}
    </Profiler>
  )
}
