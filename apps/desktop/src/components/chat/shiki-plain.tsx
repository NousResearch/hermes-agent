import type { Ref } from 'react'

/** Matches highlighted markup so loading a grammar changes color, not layout. */
export function PlainShiki({ code, elementRef }: { code: string; elementRef?: Ref<HTMLDivElement> }) {
  return (
    <div className="rs-root not-prose" ref={elementRef}>
      <pre className="shiki" style={{ backgroundColor: 'transparent', margin: 0 }}>
        <code>{code}</code>
      </pre>
    </div>
  )
}
