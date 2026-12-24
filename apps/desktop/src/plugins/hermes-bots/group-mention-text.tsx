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

import type { ComponentProps, ReactNode } from 'react'
import { Children, Fragment } from 'react'

import type { GroupChatMessages } from './group-chat-locales'
import { parseGroupChatMentions } from './group-rounds'
import type { GroupMember } from './types'

type MentionLabels = Pick<GroupChatMessages, 'mentionBot' | 'mentionEveryone' | 'mentionUser'>

export type GroupMentionKind = 'agent' | 'broadcast' | 'human'

const MENTION = /@([a-z0-9][a-z0-9._-]*)/gi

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

/** One styled `@mention`: `length` covers the `@` and the name it resolved to. */
export interface MentionSpan {
  kind: GroupMentionKind
  length: number
  start: number
}

/** Split one text node at `spans` (sorted); the visible text stays byte-identical. */
export function renderMentionSpans(text: string, spans: readonly MentionSpan[], labels: MentionLabels): ReactNode {
  const parts: ReactNode[] = []
  let last = 0

  for (const { kind, length, start } of spans) {
    // A span inside one already shown would print its text twice.
    if (start < last) {
      continue
    }

    const mention = text.slice(start, start + length)

    if (start > last) {
      parts.push(text.slice(last, start))
    }

    parts.push(
      <span className="ref font-medium" data-ref={kind} key={`${start}:${mention}`} title={labels[TITLE_KEYS[kind]]}>
        {mention}
      </span>
    )
    last = start + length
  }

  if (!parts.length) {
    return text
  }

  if (last < text.length) {
    parts.push(text.slice(last))
  }

  return <Fragment>{parts}</Fragment>
}

/** Split one text node into prose and recognized mention spans. */
export function renderGroupMentionText(text: string, members: GroupMember[], labels: MentionLabels): ReactNode {
  const spans = [...text.matchAll(MENTION)].flatMap(match => {
    const kind = classifyGroupMention(match[1], members)

    return kind ? [{ kind, length: match[0].length, start: match.index ?? 0 }] : []
  })

  return renderMentionSpans(text, spans, labels)
}

/** A `decorateText` hook that styles the direct text nodes of paragraph-level containers with `spansFor`. */
export function mentionTextDecorator(spansFor: (text: string) => MentionSpan[], labels: MentionLabels) {
  return (children: ReactNode) =>
    Children.map(children, child => (typeof child === 'string' ? renderMentionSpans(child, spansFor(child), labels) : child))
}

function mapTextChildren(children: ReactNode, members: GroupMember[], labels: MentionLabels): ReactNode {
  return Children.map(children, child => (typeof child === 'string' ? renderGroupMentionText(child, members, labels) : child))
}

/** `decorateText` hook for the shell's `MessageTextContent`: the same
 *  splitter, applied to the direct text nodes of its paragraph-level
 *  containers (p / li / td). */
export function groupMentionText(members: GroupMember[], labels: MentionLabels) {
  return (children: ReactNode) => mapTextChildren(children, members, labels)
}

/** Streamdown `components` override (older shells without
 *  `MessageTextContent`): paragraph-level containers re-render
 *  their direct text nodes through the mention splitter. Nested inline
 *  markup (bold, links) and code stay as Streamdown produced them, so a
 *  mention inside a backtick span is left literal on purpose. */
export function groupMentionComponents(members: GroupMember[], labels: MentionLabels) {
  return {
    li: ({ children, ...props }: ComponentProps<'li'>) => <li {...props}>{mapTextChildren(children, members, labels)}</li>,
    p: ({ children, ...props }: ComponentProps<'p'>) => <p {...props}>{mapTextChildren(children, members, labels)}</p>,
    td: ({ children, ...props }: ComponentProps<'td'>) => <td {...props}>{mapTextChildren(children, members, labels)}</td>
  }
}
