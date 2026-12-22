import { CompactMarkdown } from '@/components/chat/compact-markdown'
import { cn } from '@/lib/utils'

// Descriptions can come from a plugin the user has not installed. Browsing
// should never load media from the author's server.
const BLOCKED_MEDIA = ['img', 'audio', 'video', 'source', 'picture']

interface PluginDescriptionProps {
  className?: string
  text: string
}

/** Keep the host's caption typography and soft line breaks from YAML literal blocks. */
export function PluginDescription({ className, text }: PluginDescriptionProps) {
  return (
    <CompactMarkdown
      className={cn(
        'text-[length:inherit] leading-[inherit] text-inherit [&_p]:leading-[inherit] [&_p]:whitespace-pre-wrap',
        className
      )}
      disallowedElements={BLOCKED_MEDIA}
      text={text}
    />
  )
}
