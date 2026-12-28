import { useQuery } from '@tanstack/react-query'
import { useEffect, useState } from 'react'

import { getHermesConfigDefaults, type ProfileScope } from '@/hermes'
import type { ConfigFieldSchema, HermesConfigRecord } from '@/types/hermes'

import { CONFIG_SUBPAGES, configSubpageForField } from './config-subpages'
import { getNested } from './helpers'
import { openEnclosingDisclosures } from './use-deep-link-highlight'

type FieldEntry = [string, ConfigFieldSchema]

/** Settings almost nobody changes that a settings page drew unfolded on a default install. The
 *  redesign draws one only while it differs from the shipped default, or a link or Show asked for it; search
 *  always lists them. Voice provider tuning is not here: it already shows only for the chosen
 *  provider. Safety switches are not here either: a page must show that one is on. */
export const RARE_FIELDS: ReadonlySet<string> = new Set([
  'agent.tool_use_enforcement',
  'browser.auto_local_for_private_urls',
  'checkpoints.max_snapshots',
  'code_execution.mode',
  'compression.codex_gpt55_autoraise',
  'desktop.repo_scan_exclude_paths',
  'desktop.repo_scan_roots',
  'file_read_max_chars',
  'terminal.daytona_image',
  'terminal.docker_image',
  'terminal.env_passthrough',
  'terminal.modal_image',
  'terminal.persistent_shell',
  'tool_output.max_bytes',
  'tool_output.max_line_length',
  'tool_output.max_lines',
  'toolsets',
  'updates.non_interactive_local_changes',
  'voice.elevenlabs_live.instructions',
  'voice.gemini_live.instructions',
  'voice.gemini_live.turn_detection',
  'voice.grok_live.instructions'
])

/** Subpages that draw rows which are not config fields, so they are never left empty. */
const PAGES_WITH_OTHER_ROWS: ReadonlySet<string> = new Set(['advanced.desktop', 'chat.attachments'])

/** How long a page keeps its skeleton for the defaults before it draws everything instead. */
const DEFAULTS_WAIT_MS = 1500

const NO_KEYS: ReadonlySet<string> = new Set()

function atDefault(key: string, config: HermesConfigRecord, defaults: HermesConfigRecord): boolean {
  const value = getNested(config, key)

  return value === undefined || JSON.stringify(value) === JSON.stringify(getNested(defaults, key))
}

/** The image setting that belongs to the execution backend in use, for backends that have one. */
export function backendImageField(config: HermesConfigRecord | null): string {
  return `terminal.${config ? getNested(config, 'terminal.backend') : ''}_image`
}

interface RareFieldsInput {
  config: HermesConfigRecord | null
  /** Undefined until loaded, and after a failed load: then nothing is hidden. */
  defaults: HermesConfigRecord | undefined
  /** What this page draws today. */
  fields: readonly FieldEntry[]
  /** Rare keys already on screen during this visit: they stay until the page is opened again. */
  kept: ReadonlySet<string>
  /** Every field of the section, for the sibling tabs. Omitted when the page shows no tabs. */
  sectionFields?: readonly FieldEntry[]
  sectionId: string
  /** The page's Show was pressed: nothing is left out. */
  showAll?: boolean
  subpage?: string
  /** The `?field=` a link asked for. */
  target: null | string
  /** The `?page=` of the link. An agent page draws all its subpages, so there it differs from `subpage`. */
  targetPage?: null | string
}

interface RareFields {
  /** Sibling tabs that would open onto nothing. */
  emptyPages: ReadonlySet<string>
  /** Settings not shown here or behind a dropped tab. */
  hiddenCount: number
  visible: FieldEntry[]
}

export function splitRareFields({
  config,
  defaults,
  fields,
  kept,
  sectionFields = [],
  sectionId,
  showAll = false,
  subpage,
  target,
  targetPage
}: RareFieldsInput): RareFields {
  const backendImage = backendImageField(config)

  const hideable = ([key]: FieldEntry) =>
    Boolean(
      !showAll && config && defaults && RARE_FIELDS.has(key) && key !== backendImage && atDefault(key, config, defaults)
    )

  const visible = fields.filter(field => !hideable(field) || field[0] === target || kept.has(field[0]))

  // A link to a subpage that holds nothing else came for exactly these settings.
  const openPage = subpage ?? targetPage
  const onOpenPage = fields.filter(([key]) => configSubpageForField(sectionId, key) === openPage)

  const opensEmpty =
    !onOpenPage.some(field => visible.includes(field)) && !PAGES_WITH_OTHER_ROWS.has(`${sectionId}.${openPage}`)

  const shown = opensEmpty ? fields.filter(field => visible.includes(field) || onOpenPage.includes(field)) : visible
  const emptyPages = new Set<string>()
  let hiddenCount = fields.length - shown.length

  if (sectionFields.length > 0) {
    for (const { id } of CONFIG_SUBPAGES[sectionId] ?? []) {
      const siblings = sectionFields.filter(([key]) => configSubpageForField(sectionId, key) === id)

      if (
        id !== subpage &&
        siblings.length > 0 &&
        siblings.every(hideable) &&
        !PAGES_WITH_OTHER_ROWS.has(`${sectionId}.${id}`)
      ) {
        emptyPages.add(id)
        hiddenCount += siblings.length
      }
    }
  }

  return { emptyPages, hiddenCount, visible: shown }
}

/** The shipped config defaults of the machine a page edits. `settled` turns true once they loaded,
 *  failed, or took too long; `data` is undefined in the last two, and the page then hides nothing.
 *  It never turns back: a refetch after a failure must not swap an open page for its skeleton. */
function useConfigDefaults(enabled: boolean, connectionId: null | string | undefined, scope: ProfileScope | undefined) {
  const [timedOut, setTimedOut] = useState(false)

  const { data, isFetched } = useQuery({
    enabled,
    queryFn: () => getHermesConfigDefaults(scope),
    queryKey: ['hermes-config-defaults', connectionId ?? ''],
    retry: false,
    staleTime: 5 * 60 * 1000
  })

  useEffect(() => {
    if (!enabled) {
      return
    }

    const timer = window.setTimeout(() => setTimedOut(true), DEFAULTS_WAIT_MS)

    return () => window.clearTimeout(timer)
  }, [enabled])

  return { data, settled: !enabled || isFetched || timedOut }
}

interface UseRareFieldsOptions extends Omit<RareFieldsInput, 'defaults' | 'kept' | 'showAll'> {
  connectionId: null | string | undefined
  /** Classic draws every field, as it always has. */
  enabled: boolean
  scope: ProfileScope | undefined
}

/** Show's button goes away with its line, so focus moves to the first setting it brought back, or to
 *  the open tab when only sibling tabs came back. Folds around those settings open. */
function focusShown(keys: readonly string[]) {
  // Page order, which an agent page's cards and fold make differ from the field list's.
  const rows = [...document.querySelectorAll<HTMLElement>('[id^="setting-field-"]')].filter(row =>
    keys.includes(row.id.slice('setting-field-'.length))
  )

  rows.forEach(openEnclosingDisclosures)

  const [first] = rows

  if (first) {
    first.tabIndex = -1
    first.focus()
  } else {
    document.querySelector<HTMLElement>('.portal-settings-tab[aria-selected="true"]')?.focus()
  }
}

/** Which of a page's fields to draw. A rare field drawn once stays for the whole visit, so resetting
 *  one to its default never pulls it from under the cursor. The backend's image is the exception: it
 *  follows the backend picked. Show lasts until the reader leaves the section. */
export function useRareFields({ connectionId, enabled, scope, ...page }: UseRareFieldsOptions) {
  const { data: defaults, settled } = useConfigDefaults(enabled, connectionId, scope)
  const visitId = `${page.sectionId}.${page.subpage ?? ''}`
  const [visit, setVisit] = useState({ id: visitId, keys: NO_KEYS })
  const kept = visit.id === visitId ? visit.keys : NO_KEYS
  // The section Show was pressed in, and what it brought back to the page.
  const [shown, setShown] = useState<{ keys: string[]; sectionId: string } | null>(null)
  const showAll = shown?.sectionId === page.sectionId
  const split = splitRareFields({ ...page, defaults: enabled ? defaults : undefined, kept, showAll })
  const backendImage = backendImageField(page.config)

  const shownRare = settled
    ? split.visible.map(([key]) => key).filter(key => RARE_FIELDS.has(key) && key !== backendImage)
    : []

  if (visit.id !== visitId || shownRare.some(key => !kept.has(key))) {
    setVisit({ id: visitId, keys: new Set([...kept, ...shownRare]) })
  }

  if (shown && !showAll) {
    setShown(null)
  }

  useEffect(() => {
    if (shown) {
      focusShown(shown.keys)
    }
  }, [shown])

  const show = () =>
    setShown({
      keys: page.fields.filter(field => !split.visible.includes(field)).map(([key]) => key),
      sectionId: page.sectionId
    })

  return { ...split, settled, show }
}
