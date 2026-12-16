import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { useStore } from '@nanostores/react'

import type { DesktopConnectionsRegistry } from '@/global'
import { $connectionsRegistry } from '@/store/connection-registry-state'

import type { ArtifactRecord } from '../artifacts/artifact-utils'
import type { IndexedChat } from '../artifacts/item-index-snapshot'

import { chatOfItem } from './library-actions'
import { useLibraryCopy } from './library-copy'

/** The machine an item names: the registry's own label, else This device or a generic name, never its id. */
export type MachineLabel = (item: ArtifactRecord) => string | undefined

/** Joins a name and its machine, as cards and rows show and announce it. */
export const withMachine = (name: string, machine: string | undefined) => (machine ? `${name} · ${machine}` : name)

function machineName(
  connectionId: string,
  registry: DesktopConnectionsRegistry | null,
  copy: { thisDevice: string; otherMachine: string }
): string {
  const label = registry?.connections.find(connection => connection.id === connectionId)?.label?.trim()

  return label || (connectionId === LOCAL_CONNECTION_ID ? copy.thisDevice : copy.otherMachine)
}

const ownerOf = (chats: Record<string, IndexedChat>, item: ArtifactRecord) =>
  item.connectionId || chatOfItem(chats, item)?.connectionId || LOCAL_CONNECTION_ID

/** The Library lists every connected machine's items: when more than one machine is listed, each
 *  item names its machine so same-named cards and rows can be told apart; with one, none does. */
export function useMachineLabel(chats: Record<string, IndexedChat>): MachineLabel {
  const registry = useStore($connectionsRegistry)
  const copy = useLibraryCopy()
  const owners = new Set(Object.values(chats).map(chat => chat.connectionId || LOCAL_CONNECTION_ID))

  if (owners.size < 2) {
    return () => undefined
  }

  return item => machineName(ownerOf(chats, item), registry, copy)
}
