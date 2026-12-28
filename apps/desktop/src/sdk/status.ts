/** @hermes/plugin-sdk/status — a single status bar contribution, without the app barrel. */
import { createElement, type ReactNode, useSyncExternalStore } from 'react'

/** A constant or a readable atom, such as one created with the SDK's `atom`. */
export type StatusValue<T> = T | { get(): T; listen(changed: () => void): () => void }

export interface StatusChip {
  /** Plugin id. Desktop namespaces the contribution as `<id>:chip`. */
  id: string
  side?: 'left' | 'right'
  order?: number
  label: StatusValue<string>
  title?: string
  /** Without an action the chip is a passive indicator. */
  onClick?: () => void
  /** Disable the action while unavailable, without removing the chip. */
  available?: StatusValue<boolean>
  /** Called once per registration on unload, reload or disable. */
  onDispose?: () => void
}

// Structural subset of PluginContext: declarations stay usable outside Desktop.
interface ChipContext {
  register(item: { id: string; area: string; order?: number; render(): ReactNode }): () => void
  onDispose(dispose: () => void): void
}

export interface ChipPlugin {
  id: string
  register: (ctx: ChipContext) => void
}

function readable<T extends boolean | string>(value: StatusValue<T>) {
  if (!(value instanceof Object)) {
    return { get: () => value, subscribe: () => () => {} }
  }
  return { get: () => value.get(), subscribe: (changed: () => void) => value.listen(changed) }
}

/** Export the result as a plugin's default export. Desktop owns the registration
 *  lifetime; React releases the atom subscriptions when the chip unmounts. */
export function defineStatus(chip: StatusChip): ChipPlugin {
  const label = readable(chip.label)
  const available = readable(chip.available ?? true)

  function Chip() {
    const text = useSyncExternalStore(label.subscribe, label.get)
    const enabled = useSyncExternalStore(available.subscribe, available.get)

    if (!chip.onClick) {
      return createElement('span', { title: chip.title }, text)
    }

    return createElement(
      'button',
      { type: 'button', title: chip.title, disabled: !enabled, onClick: chip.onClick },
      text
    )
  }

  return {
    id: chip.id,
    register(ctx) {
      ctx.register({
        id: 'chip',
        area: chip.side === 'left' ? 'statusBar.left' : 'statusBar.right',
        order: chip.order,
        render: Chip
      })
      if (chip.onDispose) {
        ctx.onDispose(chip.onDispose)
      }
    }
  }
}
