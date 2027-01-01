import type { CompletionResponse } from '@hermes/shared/gateway-types'
import { looksLikeSlashCommand } from '@hermes/shared/slash'
import { inlineSlashTrigger } from '@hermes/shared/slash-input'
import { rankSlashItems } from '@hermes/shared/slash-score'
import { useEffect, useRef, useState } from 'react'

import type { CompletionItem } from '../app/interfaces.js'
import { findSlashCommand } from '../app/slash/registry.js'
import { $slashCatalog } from '../app/slashCatalog.js'
import { isRetiredSlashCommand, tuiOffersSlashCommand } from '../app/slashOffer.js'
import { getUiState, sessionCwd } from '../app/uiStore.js'
import type { GatewayClient } from '../gatewayClient.js'
import { t } from '../i18n/runtime.js'
import { asRpcResult, rpcErrorMessage } from '../lib/rpc.js'
import { listWidgetApps } from '../sdk/registry.js'

/** Client-side widget apps live in the TUI's registry, not the gateway — so
 *  `/` completions merge their title/metadata here. Registry-driven: a new
 *  app surfaces automatically, no hardcoded lists on either side. Matching is
 *  description-aware (ported from grok-cli's slash menu): `/timer` surfaces a
 *  widget whose help text mentions timers, not just id-prefix hits. */
export function mergeWidgetAppItems(input: string, items: CompletionItem[]): CompletionItem[] {
  // Only complete the command NAME position (no args typed yet).
  if (input.includes(' ')) {
    return items
  }

  const local = rankSlashItems(listWidgetApps(), input, app => ({ description: app.help, id: app.id }))
    .filter(app => !items.some(item => item.text === `/${app.id}`))
    .map(app => ({ display: `/${app.id}`, meta: app.help, text: `/${app.id}` }))

  return [...items, ...local]
}

/** Command-name completions the shared gateway's TUI cannot run (`tuiOffersSlashCommand`) are dropped:
 *  the backend completer is the classic CLI's, so it also offers `/handoff`, `/worktree`, `/export`.
 *  A retired name is dropped on any backend. */
export function offeredSlashCompletions(input: string, items: CompletionItem[], canonical: boolean): CompletionItem[] {
  const catalog = $slashCatalog.get()

  if (input.includes(' ')) {
    return canonical ? runnableArgCompletions(input, items, catalog) : items
  }

  const offered = (text: string) =>
    canonical ? tuiOffersSlashCommand(text, catalog, findSlashCommand) : !isRetiredSlashCommand(text, catalog)

  return items.filter(item => item.kind !== 'command' || offered(item.text))
}

/** First-argument completions for a command the owner refuses on the shared gateway keep only the
 *  arguments Ink runs itself (`/pet h` offers no `hatch`: the owner refuses `/pet hatch` there). */
function runnableArgCompletions(
  input: string,
  items: CompletionItem[],
  catalog: ReturnType<typeof $slashCatalog.get>
): CompletionItem[] {
  const [head = '', ...rest] = input.trimStart().split(/\s+/)
  const local = findSlashCommand(head.replace(/^\//, ''))

  if (rest.length > 1 || !local?.localArgs || tuiOffersSlashCommand(head, catalog, findSlashCommand)) {
    return items
  }

  return items.filter(item => local.localArgs?.includes(item.text.trim().split(/\s+/)[0]?.toLowerCase() ?? ''))
}

const CONTEXT_REF_VALUE_RE = /^@(file|folder):(.+)$/
// Quote only when the bare form would not parse back whole: keeps no-space paren/bracket
// folders (e.g. `@folder:app/(auth)/`) unquoted so typing on (`lo`, `se`) keeps browsing.
const REF_NEEDS_QUOTING_RE = /\s|^["'`]|[,.;!?)\]}]$|:\d+(?:-\d+)?$/

/** Quote a `complete.path` `@file:` / `@folder:` value for insertion in the TUI.
 *  The gateway keeps `complete.path` unquoted because Desktop quotes on commit (#180888). */
export function quoteContextCompletion(rowText: string): string {
  const match = CONTEXT_REF_VALUE_RE.exec(rowText)

  if (!match) {
    return rowText
  }

  const [, kind, value] = match

  if (!value || !REF_NEEDS_QUOTING_RE.test(value)) {
    return rowText
  }

  for (const quote of ['`', '"', "'"]) {
    if (!value.includes(quote)) {
      return `@${kind}:${quote}${value}${quote}`
    }
  }

  return rowText
}

const TAB_PATH_RE = /((?:["']?(?:[A-Za-z]:[\\/]|\.{1,2}\/|~\/|\/|@|[^"'`\s]+\/))[^\s]*)$/

export function completionRequestForInput(
  input: string
):
  | { method: 'complete.path'; params: { word: string; cwd?: string; session_id?: string }; replaceFrom: number }
  | { method: 'complete.slash'; params: { text: string }; replaceFrom: number; skillsOnly?: boolean }
  | null {
  const isSlashCommand = looksLikeSlashCommand(input)
  const pathWord = isSlashCommand ? null : (input.match(TAB_PATH_RE)?.[1] ?? null)

  // `/model` uses the two-step ModelPicker (real curated IDs).
  // Slash completion here only showed short aliases + vendor/family meta.
  if (isSlashCommand && /^\/model(?:\s|$)/.test(input)) {
    return null
  }

  // A `/token` mid-message is a skill reference dropped into prose. Detected
  // BEFORE the leading-command shape because only the first slash can be an
  // invocation — `/help /cle` is a command whose argument names a skill, and
  // routing the whole line to the backend's completer offered nothing at all.
  // It only matches a whitespace-preceded slash sitting at the caret, so
  // ordinary argument completion (`/cron ad`, `/personality alic`) is
  // untouched.
  const inline = inlineSlashTrigger(input)

  if (inline) {
    return {
      method: 'complete.slash',
      params: { text: `/${inline.query}` },
      replaceFrom: inline.start + 1,
      skillsOnly: true
    }
  }

  if (isSlashCommand) {
    return { method: 'complete.slash', params: { text: input }, replaceFrom: 1 }
  }

  if (!pathWord) {
    return null
  }

  const cwd = sessionCwd()
  // The shared gateway lists the session's own folder, so it must know which session is asking.
  const sid = getUiState().sid

  return {
    method: 'complete.path',
    params: { word: pathWord, ...(cwd ? { cwd } : {}), ...(sid ? { session_id: sid } : {}) },
    replaceFrom: input.length - pathWord.length
  }
}

/** The highlighted row, or undefined when the held rows answer older text than *text* (keys typed
 *  faster than the refresh). Enter then submits what was typed and Tab waits for the fresh menu,
 *  instead of applying a row picked for a prefix of it. */
export function freshCompletionRow(
  state: { compFor: string; compIdx: number; completions: CompletionItem[] },
  text: string
): CompletionItem | undefined {
  return state.compFor === text ? state.completions[state.compIdx] : undefined
}

export function useCompletion(input: string, blocked: boolean, gw: GatewayClient) {
  const [completions, setCompletions] = useState<CompletionItem[]>([])
  const [compIdx, setCompIdx] = useState(0)
  const [compReplace, setCompReplace] = useState(0)
  // The input the held rows answer. Rows stay on screen while the next request is in flight (no
  // blink per keystroke), so a key burst can reach Enter/Tab before they catch up: callers compare
  // this to the text they act on and treat a mismatch as a stale menu.
  const [compFor, setCompFor] = useState('')
  const ref = useRef('')

  useEffect(() => {
    const clear = () => {
      setCompletions(prev => (prev.length ? [] : prev))
      setCompIdx(prev => (prev ? 0 : prev))
      setCompReplace(prev => (prev ? 0 : prev))
      setCompFor(prev => (prev ? '' : prev))
    }

    if (blocked) {
      ref.current = ''
      clear()

      return
    }

    if (input === ref.current) {
      return
    }

    ref.current = input

    const request = completionRequestForInput(input)

    if (!request) {
      clear()

      return
    }

    const timer = setTimeout(() => {
      if (ref.current !== input) {
        return
      }

      // Skill completions are per session: project-local skills follow the
      // session's repo, so the gateway must know which session is asking.
      const sid = getUiState().sid

      const params =
        request.method === 'complete.slash' && sid ? { ...request.params, session_id: sid } : request.params

      gw.request<CompletionResponse>(request.method, params)
        .then(raw => {
          if (ref.current !== input) {
            return
          }

          const r = asRpcResult<CompletionResponse>(raw)

          const fetched =
            request.method === 'complete.slash'
              ? mergeWidgetAppItems(input, offeredSlashCompletions(input, r?.items ?? [], Boolean(gw.isCanonical)))
              : (r?.items ?? []).map(item => (item.text ? { ...item, text: quoteContextCompletion(item.text) } : item))

          // Mid-message offers SKILLS only. A built-in like `/model` or `/new`
          // acts on the app, so it's meaningless as a reference inside prose —
          // only a skill reads as "handle this part with X". Filtering here
          // rather than in the gateway keeps one completion source for both
          // shapes.
          const items =
            request.method === 'complete.slash' && request.skillsOnly
              ? fetched.filter(item => item.kind === 'skill')
              : fetched

          setCompletions(items)
          setCompIdx(0)
          setCompFor(input)
          // An inline reference replaces its own token, so the gateway's
          // `replace_from` (an offset into the synthetic `/query` it was sent)
          // doesn't apply — the caller already knows where the token starts.
          setCompReplace(
            request.method === 'complete.slash' && !request.skillsOnly ? (r?.replace_from ?? 1) : request.replaceFrom
          )
        })
        .catch((e: unknown) => {
          if (ref.current !== input) {
            return
          }

          setCompletions([
            {
              text: '',
              display: t('libText.completion.unavailable'),
              meta: e instanceof Error && e.message ? rpcErrorMessage(e) : t('libText.completion.unavailableMeta')
            }
          ])
          setCompIdx(0)
          setCompFor(input)
          setCompReplace(request.replaceFrom)
        })
    }, 60)

    return () => clearTimeout(timer)
  }, [blocked, gw, input])

  return { completions, compFor, compIdx, setCompIdx, compReplace }
}
