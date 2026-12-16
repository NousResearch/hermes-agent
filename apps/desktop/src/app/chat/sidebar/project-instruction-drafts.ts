// Unsaved .hermes.md edits outlive their editor (Escape, switching projects, a remount of the
// dialog), in memory only: nothing is written to disk and nothing survives an app restart.
// Each draft belongs to one explicit owner (machine + agent), project and folder, and carries the
// disk text and revision it was edited from, so a restored draft is still saved revision-checked.
// Without an explicit owner the dialog talks to whichever gateway is active when it asks, which can
// change between close and reopen, so such drafts are never kept.
import type { ProjectInstructionsOwner } from '@/store/project-instructions'

export interface InstructionDraft {
  content: string
  base: { content: string; revision: string }
}

const drafts = new Map<string, InstructionDraft>()

export function instructionDraftKey(
  owner: ProjectInstructionsOwner | undefined,
  projectId: string,
  folder: string
): null | string {
  return owner ? JSON.stringify([owner.connectionId, owner.profile, projectId, folder]) : null
}

export function readInstructionDraft(key: null | string): InstructionDraft | undefined {
  return key === null ? undefined : drafts.get(key)
}

export function keepInstructionDraft(key: null | string, draft: InstructionDraft): void {
  if (key !== null) {
    drafts.set(key, draft)
  }
}

/** Forgets the draft only while it is still the one edited from `revision` (and, if given, holding
 *  `content`), so a save or reload finishing late never discards newer work under the same key. */
export function dropInstructionDraft(key: null | string, revision: string, content?: string): void {
  const kept = key === null ? undefined : drafts.get(key)

  if (kept && kept.base.revision === revision && (content === undefined || kept.content === content)) {
    drafts.delete(key!)
  }
}
