import { atom } from 'nanostores'

import {
  addArtifactNote,
  type ArtifactNoteDraft,
  type ArtifactNoteStack,
  clearArtifactNotes,
  emptyArtifactNoteStack,
  removeArtifactNote
} from '@/lib/preview-annotate/artifact-notes'

/**
 * Unsent comments per artifact id. Keyed by the artifact, not the version, so
 * stepping between versions keeps every comment bound to the one it was
 * written on. In memory only: a batch is meant to be sent from this preview.
 */
export const $artifactNotes = atom<Record<string, ArtifactNoteStack>>({})

export function artifactNoteStack(artifactId: string): ArtifactNoteStack {
  return $artifactNotes.get()[artifactId] ?? emptyArtifactNoteStack()
}

function write(artifactId: string, next: ArtifactNoteStack) {
  $artifactNotes.set({ ...$artifactNotes.get(), [artifactId]: next })
}

export function saveArtifactNote(artifactId: string, draft: ArtifactNoteDraft) {
  write(artifactId, addArtifactNote(artifactNoteStack(artifactId), draft))
}

export function deleteArtifactNote(artifactId: string, noteId: string) {
  write(artifactId, removeArtifactNote(artifactNoteStack(artifactId), noteId))
}

export function clearSentArtifactNotes(artifactId: string) {
  write(artifactId, clearArtifactNotes(artifactNoteStack(artifactId)))
}
