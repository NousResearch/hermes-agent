import './portal-project-tab.css'

import { useStore } from '@nanostores/react'
import { useEffect, useRef, useState } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { useDraftOwner, useFreshDraftCwd } from '@/app/chat/sidebar/provisional-chats'
import { dropForeignDraftFolder } from '@/app/session/hooks/use-session-actions/fresh-draft-workspace'
import { Codicon } from '@/components/ui/codicon'
import { Command, CommandInput, CommandItem, CommandItemCheck, CommandList, CommandSeparator } from '@/components/ui/command'
import { PathText } from '@/components/ui/path-text'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { Tip } from '@/components/ui/tooltip'
import { displayProfilePath, pathLeaf } from '@/lib/display-path'
import { agentSidebarKey, type AgentSidebarOwner } from '@/store/agent-sidebar-preferences'
import { $draftTabFolders, draftTabFolder } from '@/store/fresh-draft-cwd'
import { $showsAdvancedChrome } from '@/store/interface-mode'
import { notifyError } from '@/store/notifications'
import { draftChatKey, mainDraftOwnerKey, trackDraftProjectChange } from '@/store/portal-project-draft'
import { matchActiveFolderPortalProject } from '@/store/portal-project-folder-match'
import {
  $pendingPortalProjectForNewChat,
  $portalAgentProjects,
  $portalOptimisticSessionProject,
  $portalProjectSessions,
  activePortalProjects,
  agentPortalProjectsFor,
  openPortalCreateProjectDialog,
  portalOptimisticKey,
  type PortalProject,
  resolvePortalProjectForSession
} from '@/store/portal-projects'
import { $portalCarriedSessions, visiblePortalCarriedRows } from '@/store/portal-projects-carried'
import { $landedPortalMemberships, portalSessionRowFor, syncPortalAgentProjects } from '@/store/portal-projects-sync'
import { pickProjectFolder } from '@/store/projects'
import { $freshDraftKey, $sessions, knownSessionOwner, ownerLookupSessionRows, sessionMatchesStoredId } from '@/store/session'
import { $sessionTiles } from '@/store/session-states'

import { requestComposerFocus } from '../focus'
import { useComposerScope } from '../scope'

import { applyDraftProject, type DraftChat, projectForFolder } from './draft-project'
import { useAgentName } from './portal-voice-strip'
import { useProjectTabCopy } from './project-tab-copy'

const NEW = 'action:new'
const OPEN = 'action:open'
const NONE = 'action:none'
const projectValue = (id: string) => `project:${id}`

interface PortalProjectTabProps {
  busy: boolean
  disabled: boolean
  /** The setup chat has no project to choose. */
  guidedChat: boolean
  /** The chat is still being read, so "no messages" is not known yet. */
  loading?: boolean
  portal: boolean
}

/**
 * Which project the next chat goes to: a tab on the composer's top-left edge, shown only while the chat is
 * unsent, so it never moves a chat that already ran. Advanced only; Simple has no folder chrome.
 */
export function PortalProjectTab(props: PortalProjectTabProps) {
  const advanced = useStore($showsAdvancedChrome)
  const view = useSessionView()
  const messagesEmpty = useStore(view.$messagesEmpty)
  const storedId = useStore(view.$storedId)
  const sessions = useStore($sessions)
  const tiles = useStore($sessionTiles)

  // A Bot Chat belongs to its bot, not to a project.
  const botChat = tiles.some(tile => tile.storedSessionId === storedId && tile.workspaceMode === 'bots')
  const sent =
    Boolean(storedId) &&
    sessions.some(row => sessionMatchesStoredId(row, storedId!) && (row.message_count ?? 0) > 0)

  if (!props.portal || props.guidedChat || !advanced || !messagesEmpty || sent || botChat || props.loading) {
    return null
  }

  return storedId ? <SessionProjectTab {...props} storedId={storedId} /> : <DraftProjectTab {...props} />
}

/** Main's new chat: nothing exists yet, the first send creates it. */
function DraftProjectTab({ busy, disabled }: PortalProjectTabProps) {
  const { connectionId, profile } = useDraftOwner()
  const draftKey = useStore($freshDraftKey)
  const folder = useFreshDraftCwd()
  const pending = useStore($pendingPortalProjectForNewChat)
  const owner = { connectionId, profile }
  const entry = agentPortalProjectsFor(useStore($portalAgentProjects), owner)
  const armed = pending && agentSidebarKey(pending.owner) === agentSidebarKey(owner) ? pending.projectId : null
  const projectId = armed ?? matchActiveFolderPortalProject(entry.projects, [folder])

  // Switching the draft's agent keeps the draft; a folder picked for the last agent must not go along.
  useEffect(() => dropForeignDraftFolder(), [connectionId, profile])

  return (
    <ProjectMenu
      chat={{ owner }}
      disabled={busy || disabled}
      folder={folder}
      key={`${draftKey}\0${chatKey({ owner })}`}
      projectId={projectId}
    />
  )
}

/** An unsent tab: its session already exists on its own machine. */
function SessionProjectTab({ busy, disabled, storedId }: PortalProjectTabProps & { storedId: string }) {
  const view = useSessionView()
  const scope = useComposerScope()
  const runtimeId = useStore(view.$runtimeId)
  const cwd = useStore(view.$cwd)
  const folder = draftTabFolder(runtimeId ?? undefined, useStore($draftTabFolders)) ?? cwd
  const sessions = useStore($sessions)
  const hydrated = useStore($portalProjectSessions)
  const carried = useStore($portalCarriedSessions)
  const optimistic = useStore($portalOptimisticSessionProject)
  const landed = useStore($landedPortalMemberships)
  const projects = useStore($portalAgentProjects)

  const owner = sessionOwner(scope, storedId)

  if (!owner || !runtimeId) {
    return null
  }

  const row = portalSessionRowFor(sessions, hydrated, owner, storedId, { carried: visiblePortalCarriedRows(carried) })

  const filingKey = portalOptimisticKey(owner, storedId)
  // An unsent tab is usually in no list yet; what it was created or last filed with stands in for its row.
  const filing = row ?? (Object.hasOwn(landed, filingKey) ? { project_id: landed[filingKey] } : undefined)

  const projectId = resolvePortalProjectForSession(
    agentPortalProjectsFor(projects, owner),
    { ...filing, cwd: folder, id: storedId },
    undefined,
    { optimistic: optimistic[filingKey] }
  )

  return (
    <ProjectMenu
      chat={{ owner, runtimeId, storedId }}
      disabled={busy || disabled}
      filingUnknown={!filing}
      folder={folder}
      key={chatKey({ owner, storedId })}
      projectId={projectId}
    />
  )
}

/** The machine and agent an existing chat lives on: its tab's own route, else its row's. */
function sessionOwner(
  scope: { connectionId?: null | string; profile?: null | string },
  storedId: string
): AgentSidebarOwner | null {
  if (scope.profile) {
    return { connectionId: scope.connectionId ?? null, profile: scope.profile }
  }

  const known = knownSessionOwner(ownerLookupSessionRows(), storedId)

  if (!known) {
    return null
  }

  return typeof known === 'string'
    ? { connectionId: null, profile: known }
    : { connectionId: known.connectionId ?? null, profile: known.targetProfile || known.profile }
}

interface ProjectMenuProps {
  chat: DraftChat
  disabled: boolean
  /** Nothing says where this chat is filed (a tab restored unsent), so No project must be written, not skipped. */
  filingUnknown?: boolean
  folder: string
  projectId: null | string
}

const chatKey = ({ owner, storedId }: DraftChat) => `${agentSidebarKey(owner)}\0${storedId ?? ''}`

function ProjectMenu({ chat, disabled, filingUnknown = false, folder, projectId }: ProjectMenuProps) {
  const copy = useProjectTabCopy()
  const { target } = useComposerScope()
  const agentLabel = useAgentName(chat.owner.profile, chat.owner.connectionId)
  const all = useStore($portalAgentProjects)
  const projects = activePortalProjects(agentPortalProjectsFor(all, chat.owner).projects)
  const current = projects.find(project => project.id === projectId)
  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState('')
  const [working, setWorking] = useState(false)
  // The folder picker and the project dialog answer later, when this chat may be sent or gone. Both unmount the
  // menu (it is keyed by chat), and a late answer then changes nothing.
  const live = useRef(false)
  // The new-project dialog takes focus itself when the menu closes for it.
  const handsFocusOn = useRef(false)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- a mount flag, not a mirrored value
  useEffect(() => {
    live.current = true

    return () => {
      live.current = false
    }
  }, [])

  const needle = query.trim().toLowerCase()
  // The current choice leads, so opening the menu and pressing Enter changes nothing, also after erasing a search.
  const ordered = current ? [current, ...projects.filter(project => project !== current)] : projects

  const shown = needle
    ? ordered.filter(project => `${project.name}\n${project.path ?? ''}`.toLowerCase().includes(needle))
    : ordered

  const setMenuOpen = (next: boolean) => {
    if (next) {
      handsFocusOn.current = false
      setQuery('')
      void syncPortalAgentProjects(chat.owner)
    }

    setOpen(next)
  }

  // A send of this chat waits for `work`. Main's draft can still be replaced or re-routed meanwhile.
  const change = async (work: (stillMine: () => boolean) => Promise<void>) => {
    if (!live.current) {
      return
    }

    const changeKey = draftChatKey(chat.runtimeId)
    const ownerKey = agentSidebarKey(chat.owner)
    const stillMine = () => Boolean(chat.storedId) || (draftChatKey() === changeKey && mainDraftOwnerKey() === ownerKey)
    setWorking(true)
    await trackDraftProjectChange(
      changeKey,
      work(stillMine).catch(err => notifyError(err, copy.failed))
    )
    setWorking(false)
  }

  const apply = (project: null | PortalProject) => change(() => applyDraftProject(chat, project))

  const choose = (project: null | PortalProject) => {
    setOpen(false)

    if (project?.id !== current?.id || (!project && filingUnknown) || (project?.path && project.path !== folder)) {
      void apply(project)
    }
  }

  const createProject = () => {
    handsFocusOn.current = true
    setOpen(false)
    openPortalCreateProjectDialog({
      agentLabel,
      name: query.trim(),
      onCreated: project => {
        void apply(project)
        requestComposerFocus(target)
      },
      owner: chat.owner
    })
  }

  const openFolder = async () => {
    setOpen(false)

    try {
      const picked = await pickProjectFolder(chat.owner)

      if (picked) {
        await change(async stillMine => {
          const project = await projectForFolder(chat.owner, picked)

          if (project && stillMine()) {
            await applyDraftProject(chat, project, picked)
          }
        })
      }
    } catch (err) {
      notifyError(err, copy.failed)
    }

    requestComposerFocus(target)
  }

  const label = current?.name ?? (folder ? pathLeaf(folder) : copy.choose)
  const path = folder ? displayProfilePath(folder) : copy.noFolder
  const segments = path.split('/')
  // The folder itself is the part worth reading, so a long path gives up its middle.
  const shortPath = segments.length > 4 ? [segments[0], '…', ...segments.slice(-2)].join('/') : path

  const projectRows = shown.map(project => (
    <CommandItem
      checked={project.id === current?.id}
      key={project.id}
      onSelect={() => choose(project)}
      value={projectValue(project.id)}
    >
      <Codicon aria-hidden className="shrink-0 opacity-70" name="folder" size="0.875rem" />
      <span className="flex min-w-0 flex-1 flex-col">
        <span className="truncate">{project.name}</span>
        {project.path ? (
          <PathText className="portal-project-tab-note" path={project.path} />
        ) : (
          <span className="portal-project-tab-note">{copy.noFolder}</span>
        )}
      </span>
      <CommandItemCheck checked={project.id === current?.id} />
    </CommandItem>
  ))

  const noneRow = (
    <CommandItem checked={!current} onSelect={() => choose(null)} value={NONE}>
      <Codicon aria-hidden className="shrink-0 opacity-70" name="circle-slash" size="0.875rem" />
      <span className="min-w-0 flex-1 truncate">{copy.none}</span>
      <CommandItemCheck checked={!current} />
    </CommandItem>
  )

  return (
    <div className="portal-project-tab" data-slot="portal-project-tab">
      <Popover onOpenChange={setMenuOpen} open={open && !disabled}>
        <Tip label={path} side="top">
          <PopoverTrigger asChild>
            <button
              aria-label={`${copy.trigger(label)}. ${path}`}
              className="portal-project-tab-trigger"
              disabled={disabled || working}
              type="button"
            >
              <Codicon
                aria-hidden
                className="shrink-0"
                name={current || folder ? 'folder' : 'new-folder'}
                size="0.875rem"
              />
              <span className="portal-project-tab-name">{label}</span>
              {folder && <span className="portal-project-tab-path">{shortPath}</span>}
              <Codicon aria-hidden className="portal-project-tab-chevron" name="chevron-down" size="0.75rem" />
            </button>
          </PopoverTrigger>
        </Tip>
        <PopoverContent
          align="start"
          className="w-80 max-w-[calc(100vw-1rem)]"
          onCloseAutoFocus={event => {
            event.preventDefault()

            if (!handsFocusOn.current) {
              requestComposerFocus(target)
            }
          }}
          side="top"
          variant="menu"
        >
          <Command label={copy.list} shouldFilter={false} variant="menu">
            <CommandInput
              autoFocus
              onValueChange={setQuery}
              placeholder={copy.search}
              value={query}
            />
            <CommandList className="portal-project-tab-list">
              {!needle && !current && noneRow}
              {projectRows}
              {needle && shown.length === 0 && (
                <div className="portal-project-tab-note portal-project-tab-empty" role="presentation">
                  {copy.empty}
                </div>
              )}
              {!needle && current && noneRow}
              <div className="portal-project-tab-actions">
                <CommandSeparator />
                <CommandItem onSelect={createProject} value={NEW}>
                  <Codicon aria-hidden className="shrink-0 opacity-70" name="new-folder" size="0.875rem" />
                  <span className="min-w-0 flex-1 truncate">
                    {query.trim() ? copy.newNamed(query.trim()) : copy.newProject}
                  </span>
                </CommandItem>
                <CommandItem onSelect={() => void openFolder()} value={OPEN}>
                  <Codicon aria-hidden className="shrink-0 opacity-70" name="folder-opened" size="0.875rem" />
                  <span className="min-w-0 flex-1 truncate">{copy.openFolder}</span>
                </CommandItem>
              </div>
            </CommandList>
          </Command>
        </PopoverContent>
      </Popover>
    </div>
  )
}
