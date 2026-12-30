import type { ReactNode } from 'react'

/**
 * USER MESSAGE VIEW — how a sent user message reads, as a contribution area.
 *
 * A quote plugin has to put the quoted passage in the message text: that text is
 * what the model reads. A contribution takes its own part out of what the bubble
 * shows and draws it below, or declines with `null`. Entries are asked in
 * registration order and the first claim wins.
 *
 * Display only: the model, edit and restore keep the full text.
 */

export const USER_MESSAGE_AREA = 'transcript.userMessage'

/** Props handed to a user-message contribution's `resolve`. */
export interface UserMessageProps {
  /** What the bubble shows if every contribution declines. Attachment refs are
   *  already out of it. */
  text: string
}

/** What a claiming contribution wants the message to show. */
export interface UserMessageView {
  /** The bubble's text, replacing {@link UserMessageProps.text}. Blank declines. */
  text: string
  /** Shown below the bubble, outside its edit button and line clamp, so it can be
   *  interactive. If it throws, the bubble shows the full text again. */
  below: ReactNode
}

/** Payload of a `transcript.userMessage` contribution's `data`. */
export interface UserMessageContribution {
  /** Called during render for each user message; keep it synchronous and
   *  side-effect free. */
  resolve: (props: UserMessageProps) => UserMessageView | null
}
