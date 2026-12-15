// The project instructions dialog's copy, composed by en_projects.ts.
import type { ProjectInstructionsTranslations } from './types_project_instructions'

export const enProjectInstructions: ProjectInstructionsTranslations = {
  menu: 'Project instructions…',
  title: 'Project instructions',
  description:
    'The rules a new chat in this project loads, for each folder. A save applies to new chats; chats already open keep the instructions they started with.',
  loading: 'Reading instructions…',
  loadFailed: 'Could not read project instructions',
  conflict: 'These folders load different rules. A new chat follows the folder it starts in.',
  primary: 'New chats start here',
  missingFolder: 'Folder not found',
  noRules: 'No instruction files. A new chat here starts without project rules.',
  status: {
    loaded: 'Loaded',
    truncated: 'Loaded, cut to the size limit',
    flagged: 'Loaded, flagged by the safety scan',
    shadowed: 'Not loaded: a higher-priority file wins',
    blocked: 'Not loaded: blocked by the safety scan',
    empty: 'Not loaded: empty',
    unreadable: 'Not loaded: could not be read',
    skipped: 'Not loaded: outside the project',
    suppressed: 'Not loaded: Hermes install folder'
  },
  tokens: count => `~${count.toLocaleString()} tokens`,
  fileLabel: name => `This folder's ${name}`,
  editHint: 'A .hermes.md here takes priority over AGENTS.md, CLAUDE.md and .cursorrules.',
  editPlaceholder: 'Rules every new chat in this folder should follow…',
  notCreated: 'Not created yet. Saving creates it.',
  saved: 'Saved. New chats in this folder use it.',
  saveFailed: 'Could not save project instructions',
  stale: 'This file changed on disk after you opened it, so your edit was not saved. Reload to see the current file.',
  reload: 'Reload',
  linked: 'This file is a link. Edit the file it points to instead.',
  managed: 'Project instructions are managed for this agent and cannot be viewed or edited here.'
}
