import { useStore } from '@nanostores/react'
import { type ReactNode, useState } from 'react'

import { $lastRoster } from '@/plugins/hermes-bots/data'
import { useBots } from '@/plugins/hermes-bots/i18n'
import { $botSections, moveBotSection, renameBotSection } from '@/plugins/hermes-bots/user-sections'
import { removeBotSectionWithUndo, SectionNameDialog, UserSectionMenu } from '@/plugins/hermes-bots/user-sections-ui'

import { agentSectionRoster } from './agent-sections'
import { type SimplifiedAgent, useSimplifiedOwner } from './use-simplified-agents'

interface AgentSectionMenuProps {
  /** Every agent the list holds, not only this section's or this machine's: a delete or rename
   *  reaches each member wherever it is listed. */
  agents: readonly SimplifiedAgent[]
  /** Draws the heading; gets the ⋯ button to place in it (null for Unassigned). */
  children: (action: ReactNode) => ReactNode
  /** null for Unassigned, which has no record and therefore no menu. */
  id: null | string
  name: string
}

/** A redesigned agent list's section heading with the classic Bots pane's options: Rename, Move up,
 *  Move down and Delete (no confirm, the toast's Undo puts the section and its members back). Same
 *  actions, same strings, same store as the classic pane; nothing of its own outlives the dialog. */
export function AgentSectionMenu({ agents, children, id, name }: AgentSectionMenuProps) {
  const b = useBots()
  const sections = useStore($botSections)
  const roster = useStore($lastRoster)
  const owner = useSimplifiedOwner()
  const [renaming, setRenaming] = useState(false)

  if (!id) {
    return <>{children(null)}</>
  }

  const order = sections.findIndex(section => section.id === id)
  const members = () => agentSectionRoster(agents, roster, owner)

  return (
    <>
      <UserSectionMenu
        canMoveDown={order >= 0 && order < sections.length - 1}
        canMoveUp={order > 0}
        id={id}
        name={name}
        onDelete={() => removeBotSectionWithUndo(id, members(), b)}
        onMove={delta => moveBotSection(id, delta)}
        onRename={() => setRenaming(true)}
      >
        {children}
      </UserSectionMenu>
      <SectionNameDialog
        initialName={name}
        mode="rename"
        onOpenChange={setRenaming}
        onSubmit={next => renameBotSection(id, next, members())}
        open={renaming}
      />
    </>
  )
}
