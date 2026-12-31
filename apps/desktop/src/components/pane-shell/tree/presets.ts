/**
 * Layout presets — the FancyZones treatment.
 *
 * A preset is a CONTRIBUTION (`area: 'layouts'`, `data: LayoutNode`): the app
 * registers its bundled presets as `source: 'core'`, plugins register theirs
 * exactly the same way, and user-saved presets round-trip through localStorage
 * and re-register as `source: 'user'`. The picker (renderer.tsx) reads one
 * uniform list via `useContributions('layouts')`.
 */

import { registry } from '@/contrib/registry'
import { readJson, writeKey } from '@/lib/storage'
import { asPanelRestore } from '@/store/desktop-metrics-areas'
import { asLayoutIntent, type Tiered } from '@/store/interface-mode'
import { $paneStates, setPaneHeightOverride, setPaneWidthOverride } from '@/store/panes'
import { $frontContentPane, isApprovalContentPane } from '@/store/session-focus'

import { allPaneIds, findGroupOfPane, isLayoutNode, type LayoutNode } from './model'
import { paneIntent } from './pane-handlers'
import { stripPresetLivePanes, stripPresetResting } from './preset-tree'
import {
  $activePresetId,
  $dismissedPanes,
  $hiddenTreePanes,
  $layoutTree,
  $userPlacedPanes,
  applyTree,
  markActivePreset,
  persistTree
} from './store'

export const LAYOUTS_AREA = 'layouts'

/**
 * A preset is the tree plus what the tree cannot say. `resting` names the
 * panes it places but leaves CLOSED — every other pane it places opens on
 * apply, so a preset states what is on screen. `tier` names the one mode
 * whose shelf carries it. Both stay off `data`, which every consumer reads as
 * a bare `LayoutNode`.
 */
export interface LayoutPresetSpec extends Tiered {
  id: string
  /** `false` keeps a preset off every picker and out of `apply_layout`; only its owner applies it. */
  listed?: false
  order: number
  resting?: readonly string[]
  title: string
  tree: LayoutNode
}

/** Drag-resized pane sizes (px) a saved deck carries: split weights live in
 *  the tree, but fixed zones (the chats list, the terminal row) size from
 *  these overrides, which applying a preset otherwise clears. */
export type PresetPaneSizes = Record<string, { height?: number; width?: number }>

type PresetExtras = Pick<LayoutPresetSpec, 'resting' | 'tier'> & { sizes?: PresetPaneSizes }

const specs = new Map<string, PresetExtras>()

export function registerBundledPresets(bundled: readonly LayoutPresetSpec[]) {
  for (const spec of bundled) {
    rememberSpec(spec.id, spec)
  }

  return registry.registerMany(
    bundled.map(({ id, listed, order, title, tree }) => ({
      id,
      area: LAYOUTS_AREA,
      title,
      order,
      data: tree,
      ...(listed === false && { enabled: false })
    }))
  )
}

function rememberSpec(id: string, { resting, sizes, tier }: PresetExtras) {
  specs.set(id, { resting, sizes, tier })
}

/** User decks have no tier, so every shelf carries them. */
export const layoutPresetTier = (id: string) => specs.get(id)?.tier

const NO_RESTING: ReadonlySet<string> = new Set()

export const layoutPresetResting = (id: string): ReadonlySet<string> => {
  const resting = specs.get(id)?.resting

  return resting ? new Set(resting) : NO_RESTING
}

// v2: v1 presets predate semantic placement (see store.ts) — retire them.
const USER_KEY = 'hermes.desktop.layoutPresets.v2'

writeKey('hermes.desktop.layoutPresets.v1', null)

/** Sizes kept outside the pane-state overrides (the redesign folds every
 *  tool's width into one panel width) report here as overrides a saved deck
 *  can carry; applying them goes back through the same pane overrides. */
type PresetSizeSource = (tree: LayoutNode) => PresetPaneSizes

const sizeSources = new Set<PresetSizeSource>()

export function registerPresetSizeSource(source: PresetSizeSource): () => void {
  sizeSources.add(source)

  return () => {
    sizeSources.delete(source)
  }
}

interface StoredPreset {
  name: string
  resting?: string[]
  sizes?: PresetPaneSizes
  tree: LayoutNode
}

const isSize = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value) && value > 0

/** Keep only finite sizes for panes the geometry still places. */
function presetSizes(sizes: unknown, tree: LayoutNode): PresetPaneSizes | undefined {
  if (!sizes || typeof sizes !== 'object') {
    return undefined
  }

  const placed = new Set(allPaneIds(tree))
  const out: PresetPaneSizes = {}

  for (const [id, size] of Object.entries(sizes as Record<string, { height?: unknown; width?: unknown }>)) {
    const width = isSize(size?.width) ? size.width : undefined
    const height = isSize(size?.height) ? size.height : undefined

    if (placed.has(id) && (width !== undefined || height !== undefined)) {
      out[id] = { ...(width !== undefined && { width }), ...(height !== undefined && { height }) }
    }
  }

  return Object.keys(out).length ? out : undefined
}

const userDisposers = new Map<string, () => void>()

/** The saved layouts this window lists: the stored ones as last read, plus what storage refused. */
const userPresets: Record<string, StoredPreset> = {}

/** Changes made here that storage refused, by id (no `saved`: a delete), and the entry they were made on. */
const refused = new Map<string, { saved?: StoredPreset; was?: string }>()

function storedRecord(): null | Record<string, unknown> {
  const stored = readJson<Record<string, unknown>>(USER_KEY)

  return stored && typeof stored === 'object' && !Array.isArray(stored) ? stored : null
}

/** A stored entry as a layout, without live tiles; null when it was nothing but tiles (#94260),
 *  undefined when this build cannot read it. */
function readPreset(entry: unknown): null | StoredPreset | undefined {
  const preset = entry as null | StoredPreset

  if (!preset || typeof preset.name !== 'string' || !isLayoutNode(preset.tree)) {
    return undefined
  }

  const tree = stripPresetLivePanes(preset.tree)

  return (
    tree && {
      name: preset.name,
      resting: stripPresetResting(preset.resting, tree),
      sizes: presetSizes(preset.sizes, tree),
      tree
    }
  )
}

/** Rewrite presets of older builds, which cloned the live tree and so baked in `session-tile:` /
 *  `preview-tile:` / `route-tile:` pane ids (#94260). Entries this build cannot read stay as they are. */
function healStoredPresets() {
  const stored = storedRecord()
  let healed = false

  for (const [id, entry] of Object.entries(stored ?? {})) {
    const preset = readPreset(entry)
    const { resting, tree } = (entry ?? {}) as Partial<StoredPreset>

    if (preset === null) {
      delete stored![id]
      healed = true
    } else if (preset && (preset.tree !== tree || preset.resting?.length !== (resting?.length ?? 0))) {
      stored![id] = preset
      healed = true
    }
  }

  if (healed) {
    writeKey(USER_KEY, JSON.stringify(stored))
  }
}

function freeId(base: string, taken: Record<string, unknown>): string {
  let id = base

  for (let suffix = 2; id in taken; suffix++) {
    id = `${base}-${suffix}`
  }

  return id
}

/** Every window shares the saved layouts, so they are read back before each change: writing the copy read at
 *  load would replace or drop what another window saved since. Unreadable storage leaves what this window has. */
export function refreshUserPresets(): Record<string, unknown> {
  const stored = storedRecord()
  const record: Record<string, unknown> = stored ?? { ...userPresets }

  for (const [id, { saved, was }] of stored ? refused : []) {
    const now = JSON.stringify(record[id])

    // Changed elsewhere since: that one stays, and a layout refused here goes beside it.
    if (saved && now !== JSON.stringify(saved)) {
      record[now === was ? id : freeId(id, record)] = saved
    } else if (!saved && now === was) {
      delete record[id]
    }
  }

  for (const id of Object.keys(userPresets)) {
    if (!readPreset(record[id])) {
      forgetUserPreset(id)
    }
  }

  for (const [id, entry] of Object.entries(record)) {
    const preset = readPreset(entry)

    if (preset && JSON.stringify(preset) !== JSON.stringify(userPresets[id])) {
      keepUserPreset(id, preset)
    }
  }

  return record
}

/** Store one change to `record`, as `refreshUserPresets` just read it. */
function storeChange(record: Record<string, unknown>, id: string, saved?: StoredPreset) {
  const was = JSON.stringify(storedRecord()?.[id])
  const { [id]: _replaced, ...rest } = record

  if (writeKey(USER_KEY, JSON.stringify(saved ? { ...record, [id]: saved } : rest))) {
    refused.clear()
  } else {
    refused.set(id, { saved, was })
  }
}

function keepUserPreset(id: string, preset: StoredPreset) {
  userPresets[id] = preset
  rememberSpec(id, preset)
  userDisposers.get(id)?.()
  userDisposers.set(
    id,
    registry.register({ id, area: LAYOUTS_AREA, source: 'user', title: preset.name, data: preset.tree })
  )
}

function forgetUserPreset(id: string) {
  delete userPresets[id]
  specs.delete(id)
  userDisposers.get(id)?.()
  userDisposers.delete(id)
}

// Register persisted user presets at module load, and follow the other windows from then on.
healStoredPresets()
refreshUserPresets()

if (typeof window !== 'undefined') {
  window.addEventListener('storage', event => {
    if (event.key === USER_KEY) {
      refreshUserPresets()
    }
  })
}

/** Save any tree as a named user preset (and make it active). A deck saved
 *  from the live layout remembers which of its panes were closed, so applying
 *  it later restores what was on screen, not just where things sat —
 *  but only for the panes a preset can carry: a live tile (session / preview /
 *  route) is a snapshot of conversations open NOW, not layout, and restoring
 *  one remounts a foreign-profile session (#94260). */
export function saveLayoutPresetTree(
  name: string,
  tree: LayoutNode,
  resting: readonly string[] = [],
  sizes?: PresetPaneSizes
): string | null {
  const trimmed = name.trim()

  if (!tree || !trimmed) {
    return null
  }

  // Presets are GEOMETRY. Strip the live tiles before the tree is ever written
  // to `hermes.desktop.layoutPresets.v2`; `applyTree` adopts the tiles that are
  // actually open into this geometry, so no open tab is lost.
  const geometry = stripPresetLivePanes(tree)

  if (!geometry) {
    return null
  }

  const base = `user-${
    trimmed
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/^-+|-+$/g, '') || Date.now().toString(36)
  }`

  // Slugs are lossy. Reuse the saved name's ID even if a lower suffix was freed.
  const record = refreshUserPresets()
  const id = Object.keys(userPresets).find(key => userPresets[key].name === trimmed) ?? freeId(base, record)

  const preset = {
    name: trimmed,
    resting: stripPresetResting(resting, geometry),
    sizes: presetSizes(sizes, geometry),
    tree: geometry
  }

  storeChange(record, id, preset)
  keepUserPreset(id, preset)
  markActivePreset(id)

  return id
}

/** Save the CURRENT tree as a named user preset (and make it active). A pane
 *  rests when it is closed — hidden, dismissed or folded to its rail — not
 *  when it merely sits behind a sibling tab. A hidden pane whose owning toggle
 *  still reads open is hidden by circumstance (files before a workspace
 *  exists), not closed: resting it would close its whole side on apply. The
 *  drag-resized sizes go with the tree, so the deck comes back as arranged. */
export function saveCurrentLayoutAs(name: string) {
  const tree = $layoutTree.get()

  if (tree) {
    const hidden = $hiddenTreePanes.get()
    const dismissed = $dismissedPanes.get()
    const closedByToggle = (id: string) => hidden.has(id) && !(paneIntent(id)?.() ?? false)
    const rests = (id: string) =>
      closedByToggle(id) || dismissed.has(id) || Boolean(findGroupOfPane(tree, id)?.minimized)
    const sizes: PresetPaneSizes = {}

    for (const [id, state] of Object.entries($paneStates.get())) {
      sizes[id] = { width: state.widthOverride, height: state.heightOverride }
    }

    for (const source of sizeSources) {
      for (const [id, size] of Object.entries(source(tree))) {
        sizes[id] = { ...sizes[id], ...size }
      }
    }

    saveLayoutPresetTree(name, tree, allPaneIds(tree).filter(rests), sizes)
  }
}

export function deleteUserPreset(id: string) {
  const name = userPresets[id]?.name
  const record = refreshUserPresets()

  // Another window may have deleted it, and given its id to another layout.
  if (name !== undefined && userPresets[id]?.name === name) {
    storeChange(record, id)
    forgetUserPreset(id)
  }
}

export const isUserPreset = (id: string) => id in userPresets

/** Apply a preset's tree (deep-cloned so live edits never mutate the preset),
 *  opening what it places and resting what it says to. In Simple the mode
 *  already decides what rests, so the open/close side of a layout pick yields
 *  to it instead of surfacing shadowed panes for the session.
 *
 *  Strips live tiles on the way in as well: a preset registered by a plugin —
 *  or handed straight to this function before a reload healed the store — must
 *  not be able to remount a baked-in session (#94260). `applyTree` adopts the
 *  tiles open right now, so the user's tabs stay where they are. */
export function applyLayoutPreset(id: string, tree: LayoutNode) {
  const geometry = stripPresetLivePanes(structuredClone(tree))

  if (!geometry) {
    return
  }

  const spec = specs.get(id)
  // The first-run demo shows the main chat alone; every other pick keeps the chat the user is in.
  const inFront = id === 'demo' ? null : $frontContentPane.get()
  const front = inFront && (isApprovalContentPane(inFront) || !allPaneIds(geometry).includes(inFront)) ? inFront : null

  asPanelRestore(() =>
    asLayoutIntent(() => {
      applyTree(geometry, id, spec?.resting, front)

      // applyTree clears every drag override; a saved deck restores its own.
      for (const [paneId, { height, width }] of Object.entries(spec?.sizes ?? {})) {
        if (width !== undefined) {
          setPaneWidthOverride(paneId, width)
        }

        if (height !== undefined) {
          setPaneHeightOverride(paneId, height)
        }
      }
    })
  )
}

/** Keep a preview through `send` (true once the pick is applied), or restore the prior layout. */
export interface PreviewUndo {
  keep: (send: () => boolean) => boolean
  revert: () => void
}

/** A preview changes only the arrangement, never the current Simple/Advanced mode. */
export function snapshotChatLayout(): PreviewUndo {
  const snapshot = {
    id: $activePresetId.get(),
    panes: $paneStates.get(),
    placed: $userPlacedPanes.get(),
    tree: $layoutTree.get()
  }

  const restore = () => {
    if (snapshot.tree) {
      $layoutTree.set(snapshot.tree)
      $paneStates.set(snapshot.panes)
      $userPlacedPanes.set(snapshot.placed)
      markActivePreset(snapshot.id)
      persistTree()
    }
  }

  return {
    // Restore before switching modes so the outgoing mode remembers the user's layout, not the preview.
    keep: send => {
      restore()

      return send()
    },
    revert: restore
  }
}
