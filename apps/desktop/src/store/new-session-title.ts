import { atom } from 'nanostores'

/** `/new <name>`'s title for the current fresh draft. The draft has no session
 *  until its first send, so the name waits here and lands right after that
 *  create. Every new draft replaces it, so it never reaches another chat. */
export const $newSessionTitle = atom<string | null>(null)

export function setNewSessionTitle(title: string | null | undefined): void {
  $newSessionTitle.set(title?.trim() || null)
}

/** Read and clear: the title names one created session only. */
export function takeNewSessionTitle(): string | null {
  const title = $newSessionTitle.get()
  $newSessionTitle.set(null)

  return title
}
