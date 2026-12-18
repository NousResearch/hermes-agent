import { ConfirmDialog, host } from '@hermes/plugin-sdk'
import type { useI18n } from '@hermes/plugin-sdk'
import { lazy, Suspense } from 'react'

import type { useRoster } from './data'
import type { useBots } from './i18n'
import { deleteBot } from './profile-ops'
import type { GroupMember, RosterRow } from './types'
import { createBotSection, moveGroupChatsToSection, renameBotSection, type SectionDialogState } from './user-sections'
import { SectionNameDialog } from './user-sections-ui'

const LazyCreateAgentDialog = lazy(() => import('./create-dialog').then(m => ({ default: m.CreateAgentDialog })))
const LazyCreateGroupChatDialog = lazy(() =>
  import('./create-dialog').then(m => ({ default: m.CreateGroupChatDialog }))
)
const LazyGroupDialog = lazy(() => import('./create-dialog').then(m => ({ default: m.GroupDialog })))
const LazyEditProfileDialog = lazy(() =>
  import('./edit-profile-dialog').then(m => ({ default: m.EditProfileDialog }))
)

interface renderRosterDialogsProps {
  b: ReturnType<typeof useBots>
  t: ReturnType<typeof useI18n>['t']
  createOpen: boolean
  setCreateOpen: (value: boolean) => void
  groupCreateOpen: boolean
  setGroupCreateOpen: (value: boolean) => void
  editing: RosterRow | null
  setEditing: (value: RosterRow | null) => void
  deleting: (RosterRow & { path?: string }) | null
  setDeleting: (value: (RosterRow & { path?: string }) | null) => void
  deletingGroup: { members: GroupMember[]; name: string } | null
  setDeletingGroup: (value: { members: GroupMember[]; name: string } | null) => void
  grouping: RosterRow | null
  setGrouping: (value: RosterRow | null) => void
  sectionDialog: SectionDialogState
  setSectionDialog: (value: SectionDialogState) => void
  roster: RosterRow[]
  activeSourceRoster: RosterRow[]
  refetch: ReturnType<typeof useRoster>['refetch']
}

export function renderRosterDialogs({
  b,
  t,
  createOpen,
  setCreateOpen,
  groupCreateOpen,
  setGroupCreateOpen,
  editing,
  setEditing,
  deleting,
  setDeleting,
  deletingGroup,
  setDeletingGroup,
  grouping,
  setGrouping,
  sectionDialog,
  setSectionDialog,
  roster,
  activeSourceRoster,
  refetch
}: renderRosterDialogsProps) {
  return (
    <>
      {createOpen ? (
        <Suspense fallback={null}>
          <LazyCreateAgentDialog
            onClose={() => {
              setCreateOpen(false)
              void refetch()
            }}
            onConfigureModel={setEditing}
            open={createOpen}
            roster={activeSourceRoster}
          />
        </Suspense>
      ) : null}
      {groupCreateOpen ? (
        <Suspense fallback={null}>
          <LazyCreateGroupChatDialog
            onClose={() => setGroupCreateOpen(false)}
            onCreated={(group, origin) => void import('./group-chat-view').then(m => m.openGroupChat(group, origin))}
            open={groupCreateOpen} // The dialog applies the active gateway mode to
            // the full roster before allowing a group to be created.
            roster={roster}
          />
        </Suspense>
      ) : null}
      <SectionNameDialog
        initialName={sectionDialog?.mode === 'rename' ? sectionDialog.name : ''}
        mode={sectionDialog?.mode === 'rename' ? 'rename' : 'create'}
        onOpenChange={open => {
          if (!open) {
            setSectionDialog(null)
          }
        }}
        onSubmit={name => {
          if (sectionDialog?.mode === 'rename') {
            renameBotSection(sectionDialog.id, name, roster)
          } else {
            const section = createBotSection(name, sectionDialog?.bot ? [sectionDialog.bot] : [])

            if (section && sectionDialog?.group) {
              moveGroupChatsToSection([sectionDialog.group], section.id)
            }
          }
        }}
        open={Boolean(sectionDialog)}
      />
      {editing ? (
        <Suspense fallback={null}>
          <LazyEditProfileDialog
            bot={editing}
            onClose={() => {
              setEditing(null)
              void refetch()
            }}
            open={Boolean(editing)}
          />
        </Suspense>
      ) : null}
      {grouping ? (
        <Suspense fallback={null}>
          <LazyGroupDialog
            bot={grouping}
            onClose={() => setGrouping(null)}
            onCreated={(group, origin) => void import('./group-chat-view').then(m => m.openGroupChat(group, origin))}
          />
        </Suspense>
      ) : null}
      <ConfirmDialog
        busyLabel="Deleting…"
        confirmLabel={t.common.delete}
        description={
          deleting ? (
            <span>
              {'This will permanently delete the bot '}
              <span className="font-medium text-foreground">{deleting.name}</span>
              {' and its associated Hermes profile at '}
              <span className="font-mono text-xs">{deleting.path}</span>. This cannot be undone.
            </span>
          ) : null
        }
        destructive
        doneLabel="Deleted"
        onClose={() => setDeleting(null)}
        onConfirm={async () => {
          if (!deleting) {
            return
          }

          const name = deleting.name
          await deleteBot(deleting)
          await refetch()
          host.notify({
            kind: 'success',
            message: `Deleted profile ${name}`
          })
        }}
        open={Boolean(deleting)}
        title={b.bot.deleteTitle}
      />
      <ConfirmDialog
        busyLabel={b.group.disbanding}
        confirmLabel={b.group.disbandAction}
        description={
          deletingGroup
            ? <span>{b.group.disbandDescPrefix}<span className="font-medium text-foreground">{deletingGroup.name}</span>{b.group.disbandDescSuffix(deletingGroup.members.length)}</span>
            : null
        }
        destructive
        doneLabel={b.group.disbandDone}
        onClose={() => setDeletingGroup(null)}
        onConfirm={async () => {
          if (!deletingGroup) {
            return
          }

          const { disbandGroupChat } = await import('./group-chat-view')
          await disbandGroupChat(deletingGroup.name, deletingGroup.members)
          host.notify({
            kind: 'success',
            message: b.group.disbanded(deletingGroup.name)
          })
        }}
        open={Boolean(deletingGroup)}
        title={b.group.disbandTitle}
      />
    </>
  )
}
