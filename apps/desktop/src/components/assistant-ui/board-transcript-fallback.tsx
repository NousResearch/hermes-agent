import { useEffect, useState } from 'react'
import { Streamdown, type StreamdownProps } from 'streamdown'

import { hermesApiAs, resolveOwnerNow } from '@/api/client'
import { useComposerScope } from '@/app/chat/composer/scope'

const BOARD_MARKDOWN_TAGS = [
  'a',
  'blockquote',
  'br',
  'code',
  'del',
  'em',
  'h1',
  'h2',
  'h3',
  'h4',
  'h5',
  'h6',
  'hr',
  'img',
  'li',
  'ol',
  'p',
  'pre',
  'strong',
  'table',
  'tbody',
  'td',
  'th',
  'thead',
  'tr',
  'ul'
]
const NO_REHYPE: NonNullable<StreamdownProps['rehypePlugins']> = []
const BOARD_MARKDOWN_COMPONENTS: NonNullable<StreamdownProps['components']> = {
  img: ({ alt }) => (alt ? <span>{alt}</span> : null)
}
const boardLink: NonNullable<StreamdownProps['urlTransform']> = url => (/^https?:\/\/[^\s\\<>]+$/i.test(url) ? url : '')

export function parseBoardReference(text: string): string | undefined {
  return /^::blocks\{\s*id=(['"])([a-f0-9]{8})\1\s*\}$/.exec(text.trim())?.[2]
}

export function isIncompleteBoardReference(text: string): boolean {
  const line = text.trim()
  // Only a standalone transport line is reserved. In particular do not mask
  // unknown directives or prose that happens to discuss a directive.
  return /^::blocks\{[^{}\r\n]{0,80}\}?$/.test(line) || line === '::blocks'
}

interface BoardFallbackProps {
  id: string
  streaming: boolean
}

export function BoardTranscriptFallback({ id, streaming }: BoardFallbackProps) {
  const { connectionId, profile, profileOnly } = useComposerScope()
  const owner = resolveOwnerNow({ connectionId: profileOnly ? null : connectionId, profile })
  const { connectionId: ownerConnection, profile: ownerProfile } = owner
  const key = JSON.stringify([ownerConnection, ownerProfile, id])
  const [snapshot, setSnapshot] = useState<{ key: string; text: string }>()

  useEffect(() => {
    if (streaming) {
      return
    }
    let current = true
    void hermesApiAs<unknown>(
      { connectionId: ownerConnection, profile: ownerProfile },
      { path: `/api/plugins/hermes-genui/transcript/blocks/${id}`, timeoutMs: 5000 }
    )
      .then(data => {
        if (current && data && typeof data === 'object' && 'markdown' in data && typeof data.markdown === 'string') {
          setSnapshot({ key, text: data.markdown })
        }
      })
      .catch(() => {
        // Missing board/plugin and legacy gateways have no data to display.
        // Do not log model text, board identifiers, or a request URL.
        if (current) {
          console.debug('Board transcript fallback unavailable')
        }
      })
    return () => {
      current = false
    }
  }, [id, key, ownerConnection, ownerProfile, streaming])

  if (streaming || snapshot?.key !== key || !snapshot.text) {
    return null
  }
  return (
    <div className="whitespace-pre-wrap wrap-anywhere" data-slot="board-transcript-fallback">
      <Streamdown
        allowedElements={BOARD_MARKDOWN_TAGS}
        components={BOARD_MARKDOWN_COMPONENTS}
        controls={false}
        mode="static"
        rehypePlugins={NO_REHYPE}
        skipHtml
        urlTransform={boardLink}
      >
        {snapshot.text}
      </Streamdown>
    </div>
  )
}
