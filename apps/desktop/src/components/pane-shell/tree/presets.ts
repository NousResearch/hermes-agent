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
import { readJson, writeJson, writeKey } from '@/lib/storage'
import { asLayoutIntent, type Tiered } from '@/store/interface-mode'
import { $paneStates, applyPaneSizes, type PaneSizeOverride } from '@/store/panes'

import { allPaneIds, findGroupOfPane, isLayoutNode, type LayoutNode } from './model'
import { stripPresetLivePanes, stripPresetResting } from './preset-tree'
import {
  $activePresetId,
  $dismissedPanes,
  $hiddenTreePanes,
  $layoutTree,
  $userPlacedPanes,
  applyTree,
  markActivePreset,
  persistTree,
  undismissTreePanes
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
  /** Sizes this preset declares; panes it does not name keep the user's size. */
  paneSizes?: Record<string, PaneSizeOverride>
  resting?: readonly string[]
  title: string
  tree: LayoutNode
}

const specs = new Map<string, Pick<LayoutPresetSpec, 'paneSizes' | 'resting' | 'tier'>>()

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

function rememberSpec(
  id: string,
  { paneSizes, resting, tier }: Pick<LayoutPresetSpec, 'paneSizes' | 'resting' | 'tier'>
) {
  specs.set(id, { paneSizes, resting, tier })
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

interface StoredPreset {
  name: string
  /** Sizes captured when the preset was saved; only panes it names are restored. */
  paneSizes?: Record<string, PaneSizeOverride>
  resting?: string[]
  tree: LayoutNode
}

/** Snapshot the drag-resize overrides of the panes a preset places. */
function capturePaneSizes(tree: LayoutNode): Record<string, PaneSizeOverride> {
  const states = $paneStates.get()
  const sizes: Record<string, PaneSizeOverride> = {}

  for (const paneId of allPaneIds(tree)) {
    const state = states[paneId]

    if (!state) {
      continue
    }

    if (state.widthOverride === undefined && state.heightOverride === undefined) {
      continue
    }

    sizes[paneId] = {
      ...(state.widthOverride !== undefined && { width: state.widthOverride }),
      ...(state.heightOverride !== undefined && { height: state.heightOverride })
    }
  }

  return sizes
}

const userDisposers = new Map<string, () => void>()

function loadUserPresets(): Record<string, StoredPreset> {
  const parsed = readJson<Record<string, StoredPreset>>(USER_KEY) ?? {}
  const out: Record<string, StoredPreset> = {}
  let healed = false

  for (const [id, preset] of Object.entries(parsed)) {
    if (!preset || typeof preset.name !== 'string' || !isLayoutNode(preset.tree)) {
      continue
    }

    // Heal presets written by older builds, which cloned the live tree and so
    // baked in `session-tile:` / `preview-tile:` / `route-tile:` pane ids
    // (#94260). A preset that was ONLY such a snapshot has no geometry left
    // and is dropped.
    const tree = stripPresetLivePanes(preset.tree)

    if (!tree) {
      healed = true

      continue
    }

    const resting = stripPresetResting(preset.resting, tree)

    if (tree !== preset.tree || resting.length !== (preset.resting?.length ?? 0)) {
      healed = true
    }

    out[id] = { ...preset, resting, tree }
    rememberSpec(id, out[id])
  }

  if (healed) {
    persistUserPresets(out)
  }

  return out
}

function persistUserPresets(presets: Record<string, StoredPreset>) {
  writeJson(USER_KEY, presets)
}

function registerUserPreset(id: string, preset: StoredPreset) {
  userDisposers.get(id)?.()
  userDisposers.set(
    id,
    registry.register({ id, area: LAYOUTS_AREA, source: 'user', title: preset.name, data: preset.tree })
  )
}

// Register persisted user presets at module load.
const userPresets = loadUserPresets()

for (const [id, preset] of Object.entries(userPresets)) {
  registerUserPreset(id, preset)
}

/** A preset id that is free: a second preset with the same name gets `-2`,
 *  `-3`… instead of silently replacing the first. */
function freshPresetId(name: string): string {
  const slug =
    name
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/^-+|-+$/g, '') || Date.now().toString(36)
  const base = `user-${slug}`
  const taken = new Set([...Object.keys(userPresets), ...registry.getArea(LAYOUTS_AREA).map(preset => preset.id)])

  if (!taken.has(base)) {
    return base
  }

  let suffix = 2

  while (taken.has(`${base}-${suffix}`)) {
    suffix++
  }

  return `${base}-${suffix}`
}

export interface SavePresetOptions {
  /** Overwrite this preset id explicitly instead of slugging a new one. */
  id?: string
}

/** Save any tree as a named user preset (and make it active). A deck saved
 *  from the live layout remembers which of its panes were closed, and the
 *  sizes they held, so applying it later restores what was on screen, not just
 *  where things sat — but only for the panes a preset can carry: a live tile
 *  (session / preview / route) is a snapshot of conversations open NOW, not
 *  layout, and restoring one remounts a foreign-profile session (#94260). */
export function saveLayoutPresetTree(
  name: string,
  tree: LayoutNode,
  resting: readonly string[] = [],
  options: SavePresetOptions = {}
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

  const id = options.id ?? freshPresetId(trimmed)
  const paneSizes = capturePaneSizes(geometry)
  const preset: StoredPreset = {
    name: trimmed,
    resting: stripPresetResting(resting, geometry),
    tree: geometry,
    ...(Object.keys(paneSizes).length > 0 && { paneSizes })
  }

  userPresets[id] = preset
  persistUserPresets(userPresets)
  rememberSpec(id, preset)
  registerUserPreset(id, preset)
  markActivePreset(id)

  return id
}

/** Save the CURRENT tree as a named user preset (and make it active). A pane
 *  rests when it is closed — hidden, dismissed or folded to its rail — not
 *  when it merely sits behind a sibling tab. */
export function saveCurrentLayoutAs(name: string) {
  const tree = $layoutTree.get()

  if (tree) {
    const hidden = $hiddenTreePanes.get()
    const dismissed = $dismissedPanes.get()
    const rests = (id: string) => hidden.has(id) || dismissed.has(id) || Boolean(findGroupOfPane(tree, id)?.minimized)

    saveLayoutPresetTree(name, tree, allPaneIds(tree).filter(rests))
  }
}

export function deleteUserPreset(id: string) {
  if (!(id in userPresets)) {
    return
  }

  delete userPresets[id]
  specs.delete(id)
  persistUserPresets(userPresets)
  userDisposers.get(id)?.()
  userDisposers.delete(id)

  if ($activePresetId.get() === id) {
    markActivePreset('custom')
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
  const declared = allPaneIds(geometry)

  // Restore only the sizes this preset declares, and reopen the panes it
  // places: a layout that says what is on screen must not leave them hidden.
  applyPaneSizes(declared, spec?.paneSizes)
  undismissTreePanes(declared)

  asLayoutIntent(() => applyTree(geometry, id, spec?.resting))
}

/** Keep a preview through `send` (true once the pick is applied), or restore the prior layout. */
export interface PreviewUndo {
  keep: (send: () => boolean) => boolean
  revert: () => void
}

/** A preview changes only the arrangement, never the current Simple/Advanced mode. */
export function snapshotChatLayout(): PreviewUndo {
  const snapshot = {
    dismissed: $dismissedPanes.get(),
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
      $dismissedPanes.set(snapshot.dismissed)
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
