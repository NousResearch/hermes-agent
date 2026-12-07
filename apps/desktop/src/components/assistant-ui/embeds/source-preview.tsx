import { cn } from '@/lib/utils'

// The fence source as plain text: what a rich renderer (mermaid, chart) shows
// while the message streams (muted) and when its source cannot be drawn.
export function SourcePreview({ code, muted }: { code: string; muted?: boolean }) {
  return (
    <pre
      className={cn(
        'overflow-auto p-3 font-mono text-[0.7rem] leading-relaxed whitespace-pre-wrap wrap-anywhere',
        muted ? 'text-muted-foreground/70' : 'text-foreground/90'
      )}
    >
      {code}
    </pre>
  )
}
