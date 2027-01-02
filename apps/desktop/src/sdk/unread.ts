// The unread dot and read state the SDK barrel re-exports whole: what a plugin writes for
// sessions core cannot see, and the read state of chats no list shows.

/** Whether a chat is in front of the user (visible, focused window; transcript not covered), and a
 *  subscription to changes of that answer: the rule core's reads use, for a plugin's own dot. */
export { chatInView, listenChatInView } from '@/store/open-chat-read'
/** THE unread store behind `SessionStatusDot`'s emerald dot. A plugin that
 *  learns out-of-band that a session produced something the user hasn't seen
 *  (a roster poll's activity watermark, say) writes HERE rather than keeping
 *  its own unread map — core's dot only paints what this store claims, and a
 *  parallel map means a second badge that drifts. Works for sessions core
 *  cannot see: a hidden session is never in the session list, so the backend
 *  watermark can never claim it, but the transient marker resolves to the id
 *  you pass. Key every call by the SAME stored id you hand the dot.
 *  `markSessionUnreadFinished` lights it, `ackStoredSessionId` clears it when
 *  the user opens the session, `forgetSessionUnread` drops it when the session
 *  is gone. Pass the owning profile — a hidden session has no row to read it
 *  from, and the persisted half is bucketed per profile. */
export {
  ackStoredSessionId,
  forgetBotChatUnread,
  forgetSessionUnread,
  markSessionUnreadFinished,
  noteUnseenBotReply,
  setBotChatUnreadOwners,
  waitForBotChatReply
} from '@/store/session-unread'
/** A plugin that knows chats no list shows (a bot's own chat) publishes their backend read state here,
 *  keyed by the plugin. Core then records the read on that chat's gateway as for a listed one: once its
 *  transcript is on screen in a focused window, and again for a reply that lands while it is. */
export { type HiddenChatRead, setHiddenChatReadRows } from '@/store/session-unread-remote'
