import { atom } from 'nanostores'

/** Where a chat's model, effort or speed was changed: beside its message box, or in a reply for that chat alone. */
export type ChangeSource = 'message-box' | 'reply'

export const unansweredKey = (source: ChangeSource, runtimeId: null | string) => `${source}:${runtimeId}`

/** Changes the gateway has not answered yet. The model list of one source stays shut while the other's change is
 *  open: both undo the same chat, and a refusal could not tell which value new chats should keep. */
export const $unansweredChanges = atom<readonly string[]>([])

export async function trackChange<T>(source: ChangeSource, runtimeId: string, change: Promise<T>): Promise<T> {
  const key = unansweredKey(source, runtimeId)
  $unansweredChanges.set([...$unansweredChanges.get(), key])

  try {
    return await change
  } finally {
    const left = $unansweredChanges.get()
    $unansweredChanges.set(left.toSpliced(left.indexOf(key), 1))
  }
}
