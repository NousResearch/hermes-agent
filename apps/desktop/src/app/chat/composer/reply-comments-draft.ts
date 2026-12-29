import { isSlashCommandText } from '@/lib/chat-runtime'
import { clearReplyComments, replyCommentsFor, replyCommentsMessage } from '@/store/reply-comments'
import { replyTargetFor, setReplyTarget } from '@/store/reply-target'

interface CommentedDraft {
  /** False while the composer would refuse the send, or is editing a queued message. */
  canSend: boolean
  draft: string
  load: (text: string) => void
  sessionKey: null | string | undefined
}

/** Wrap a composer send so the chat's saved comments become part of the draft as it leaves. Sending,
 *  steering, queueing, holding and giving a refused message back then all treat them as words the user
 *  typed. A slash command, or a send that cannot go now, leaves them in their list. */
export const sendWithReplyComments =
  (read: () => CommentedDraft) =>
  <A extends unknown[]>(send: (...args: A) => void) =>
  (...args: A): void => {
    const { canSend, draft, load, sessionKey } = read()
    const comments = replyCommentsFor(sessionKey)

    if (sessionKey && comments.length && canSend && !isSlashCommandText(draft)) {
      // A whole-message quote already pending keeps the reply header.
      const { replyTo, text } = replyCommentsMessage(comments, draft, !replyTargetFor(sessionKey))

      if (replyTo) {
        setReplyTarget(sessionKey, replyTo)
      }

      load(text)
      clearReplyComments(sessionKey)
    }

    send(...args)
  }
