import { type BundledLocale, useI18n } from '@/i18n'
import { redesignCopyLazy } from '@/i18n/redesign-copy'

/** Redesigned sidebar projects copy (portal-agent-projects.tsx & portal-create-project-dialog.tsx). */
export interface PortalProjectsCopy {
  newChat: string
  newChatIn: (project: string) => string
  projectActions: (project: string) => string
  renameLabel: (project: string) => string
  addFolder: string
  attachFolder: string
  choosingFolder: string
  removeFolder: string
  deleteProject: string
  deleteConfirmTitle: (project: string) => string
  attachedFolderToast: (project: string) => string
  deletedToast: (project: string) => string
  createdToast: (project: string) => string
  createTitle: string
  createForAgent: (agent: string) => string
  createForAgentAndMove: (agent: string, session: string) => string
  nameLabel: string
  namePlaceholder: string
  nameTooLong: (max: number) => string
  nameDuplicate: (name: string) => string
  folderLabel: string
  optionalLabel: string
  undo: string
  folderHint: string
  creating: string
  createAndMove: string
  createProject: string
  /** One-time import of chats filed into projects in this browser's `localStorage`. */
  importPrompt: (count: number) => string
  importSync: string
  importSyncing: string
  importDismiss: string
  importRetry: (count: number) => string
  importPartial: (imported: number, failed: number) => string
  importDone: (count: number) => string
  importNothing: string
}
const en: PortalProjectsCopy = {
    newChat: 'New chat',
    newChatIn: project => `New chat in ${project}`,
    projectActions: project => `Project actions: ${project}`,
    renameLabel: project => `Rename ${project}`,
    addFolder: 'Add folder…',
    attachFolder: 'Attach folder…',
    choosingFolder: 'Choosing folder…',
    removeFolder: 'Remove folder',
    deleteProject: 'Delete project',
    deleteConfirmTitle: project => `Delete “${project}”?`,
    attachedFolderToast: project => `Attached folder to ${project}.`,
    deletedToast: project => `${project} deleted.`,
    createdToast: project => `${project} created.`,
    createTitle: 'Create a new project',
    createForAgent: agent => `Create a project for ${agent}.`,
    createForAgentAndMove: (agent, session) => `Create a project for ${agent} and move ${session}.`,
    nameLabel: 'Name',
    namePlaceholder: 'Launch prep',
    nameTooLong: max => `Use ${max} characters or fewer so the name fits in the sidebar.`,
    nameDuplicate: name => `A project named “${name}” already exists for this agent.`,
    undo: 'Undo',
    folderLabel: 'Folder',
    optionalLabel: 'Optional',
    folderHint: 'New chats in this project start in this folder with Git and file tools attached.',
    creating: 'Creating…',
    createAndMove: 'Create and move',
    createProject: 'Create project',
    importPrompt: count => `Sync ${count} local project filing${count === 1 ? '' : 's'} to this Hermes?`,
    importSync: 'Sync',
    importSyncing: 'Syncing…',
    importDismiss: 'Dismiss',
    importRetry: count => `Sync ${count} local project filing${count === 1 ? '' : 's'}…`,
    importPartial: (imported, failed) =>
      `Synced ${imported} chat${imported === 1 ? '' : 's'}; ${failed} failed and can be retried.`,
    importDone: count => `Synced ${count} local project filing${count === 1 ? '' : 's'} to this Hermes.`,
    importNothing: 'All local project filings were already synced or no longer apply.'
  }
async function loadPortalProjectsCopyLocale(locale: Exclude<BundledLocale, 'en'>): Promise<PortalProjectsCopy> {
  const mod = await import('./portal-projects-copy-locales')

  return locale === 'zh-hant' ? mod.zhHant : mod[locale]
}

export const portalProjectsCopy = redesignCopyLazy('portalProjects', en, loadPortalProjectsCopyLocale)

export function usePortalProjectsCopy(): PortalProjectsCopy {
  return portalProjectsCopy(useI18n().locale)
}
