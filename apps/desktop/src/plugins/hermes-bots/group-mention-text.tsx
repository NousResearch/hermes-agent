/**
 * Semantic @mention rendering for group-room transcripts (#91359).
 *
 * Presentation only: the stored text, the copy button, prompt payloads and
 * `parseGroupChatMentions` are untouched. At render time every `@token` in a
 * text node is classified with the SAME parser the round loop uses, so a token
 * is styled exactly when routing would honour it — unknown handles, e-mail
 * addresses and Matrix ids stay plain prose. Recognized mentions become the
 * app's inline-reference form (`.ref` + `data-ref` kind: `agent` / `human` /
 * `broadcast`), i.e. accent text with weight, never a pill.
 */

import type { ComponentProps, ReactElement, ReactNode } from 'react'
import { Children, cloneElement, Fragment, isValidElement } from 'react'

import type { GroupChatMessages } from './group-chat-locales'
import { parseGroupChatMentions } from './group-rounds'
import type { GroupMember } from './types'

type MentionLabels = Pick<GroupChatMessages, 'mentionBot' | 'mentionEveryone' | 'mentionUser'>

export type GroupMentionKind = 'agent' | 'broadcast' | 'human'

const MENTION = /@([a-z0-9][a-z0-9._-]*)/gi

/** Inline wrappers Streamdown emits around bot markdown (`**@bot**`, `_@bot_`). */
const NESTED_INLINE = new Set(['b', 'del', 'em', 'i', 'mark', 'small', 'span', 'strong', 'u'])

/** Streamdown renders some inline tags through its own components (`strong` becomes
 *  `MarkdownStrong`) rather than a native element. Walk only those wrappers that are
 *  plain emphasis; links and code keep their own components and stay literal. */
const NESTED_INLINE_COMPONENTS = new Set(['MarkdownStrong'])

function isNestedInline(type: unknown): boolean {
  if (typeof type === 'string') {
    return NESTED_INLINE.has(type)
  }

  const displayName = (type as { displayName?: unknown } | null)?.displayName

  return typeof displayName === 'string' && NESTED_INLINE_COMPONENTS.has(displayName)
}

/** What a lone `@token` means in this room, or null when routing ignores it. */
export function classifyGroupMention(token: string, members: GroupMember[]): GroupMentionKind | null {
  const handle = token.toLowerCase()

  if (handle === 'user') {
    return 'human'
  }

  const parsed = parseGroupChatMentions(`@${token}`, members)

  if (parsed.everyone) {
    return 'broadcast'
  }

  return parsed.mentioned.size ? 'agent' : null
}

const TITLE_KEYS = {
  agent: 'mentionBot',
  broadcast: 'mentionEveryone',
  human: 'mentionUser'
} as const

/** Lower-case handle -> the name shown for it. */
type MentionNames = ReadonlyMap<string, string>

/** A mention as shown: the agent's name for its handle, where the room has one. A handle at the end of a sentence
 *  takes its full stop into the token. */
function shownMention(token: string, names?: MentionNames) {
  const handle = names?.has(token.toLowerCase()) ? token : token.replace(/[._-]+$/, '')
  const name = names?.get(handle.toLowerCase())

  return name ? { handle, text: `@${name}${token.slice(handle.length)}` } : null
}

/** Split one text node into prose and recognized mention spans. */
export function renderGroupMentionText(text: string, members: GroupMember[], labels: MentionLabels, names?: MentionNames): ReactNode {
  const parts: ReactNode[] = []
  let last = 0

  for (const match of text.matchAll(MENTION)) {
    const kind = classifyGroupMention(match[1], members)

    if (!kind) {
      continue
    }

    const start = match.index ?? 0
    const shown = kind === 'agent' ? shownMention(match[1], names) : null
    const label = labels[TITLE_KEYS[kind]]

    if (start > last) {
      parts.push(text.slice(last, start))
    }

    parts.push(
      <span className="ref font-medium" data-ref={kind} key={`${start}:${match[0]}`} title={shown ? `${label} · @${shown.handle}` : label}>
        {shown?.text ?? match[0]}
      </span>
    )
    last = start + match[0].length
  }

  if (!parts.length) {
    return text
  }

  if (last < text.length) {
    parts.push(text.slice(last))
  }

  return <Fragment>{parts}</Fragment>
}

function mapTextChildren(children: ReactNode, members: GroupMember[], labels: MentionLabels, names?: MentionNames): ReactNode {
  return Children.map(children, child => {
    if (typeof child === 'string') {
      return renderGroupMentionText(child, members, labels, names)
    }

    if (!isValidElement(child)) {
      return child
    }

    const element = child as ReactElement<{ children?: ReactNode }>

    if (element.type === Fragment) {
      return <Fragment>{mapTextChildren(element.props.children, members, labels, names)}</Fragment>
    }

    if (isNestedInline(element.type)) {
      return cloneElement(element, undefined, mapTextChildren(element.props.children, members, labels, names))
    }

    return child
  })
}

/** `decorateText` hook for the shell's `MessageTextContent`: the same
 *  splitter, applied to the text nodes of its paragraph-level containers
 *  (p / li / td). Nested emphasis is walked so a bot's `**@name**` still
 *  colours; code and links stay literal. */
export function groupMentionText(members: GroupMember[], labels: MentionLabels, names?: MentionNames) {
  return (children: ReactNode) => mapTextChildren(children, members, labels, names)
}

/** Streamdown `components` override (older shells without
 *  `MessageTextContent`): paragraph-level containers re-render
 *  their text through the mention splitter. Nested emphasis is walked
 *  so a bot's `**@name**` still colours; a mention inside a backtick
 *  or a link stays literal on purpose. */
export function groupMentionComponents(members: GroupMember[], labels: MentionLabels, names?: MentionNames) {
  return {
    li: ({ children, ...props }: ComponentProps<'li'>) => <li {...props}>{mapTextChildren(children, members, labels, names)}</li>,
    p: ({ children, ...props }: ComponentProps<'p'>) => <p {...props}>{mapTextChildren(children, members, labels, names)}</p>,
    td: ({ children, ...props }: ComponentProps<'td'>) => <td {...props}>{mapTextChildren(children, members, labels, names)}</td>
  }
}
