import { type IframeHTMLAttributes, type RefObject, useCallback, useEffect, useRef } from 'react'

import { browserBootstrap, endpointUrl } from '@/lib/browser-transport'
import { isBrowserHostedDesktop } from '@/lib/platform'

import { allowedSandboxTokens, SANDBOXED_FRAME_DEFAULT_SANDBOX } from './sandboxed-frame'

interface PreviewDocumentFrameProps extends IframeHTMLAttributes<HTMLIFrameElement> {
  frameRef?: RefObject<HTMLIFrameElement | null>
  srcDoc: string
}

/** A served preview gets its own CSP; srcdoc would inherit the renderer's.
 *  `sandbox` goes through SandboxedFrame's allowlist, and leaving it out means the
 *  default posture: a srcdoc frame with no sandbox attribute has the app's origin.
 *  An explicit '' stays '' (no scripts). */
export function PreviewDocumentFrame({ frameRef, srcDoc, sandbox, ...props }: PreviewDocumentFrameProps) {
  const localFrame = useRef<HTMLIFrameElement>(null)
  const frame = frameRef ?? localFrame
  const browser = isBrowserHostedDesktop()
  const src = browser ? endpointUrl('/assets/webapp-preview.html', browserBootstrap()?.basePath || '').href : undefined
  const posture = sandbox === undefined ? SANDBOXED_FRAME_DEFAULT_SANDBOX : allowedSandboxTokens(sandbox)
  const scripts = posture.split(' ').includes('allow-scripts')

  const send = useCallback(() => {
    if (browser) {
      frame.current?.contentWindow?.postMessage({ type: 'hermes-preview-document', html: srcDoc, scripts }, '*')
    }
  }, [browser, frame, srcDoc, scripts])

  useEffect(send, [send])

  if (!browser) {
    return <iframe {...props} ref={frame} sandbox={posture} srcDoc={srcDoc} />
  }

  return <iframe {...props} onLoad={send} ref={frame}
    referrerPolicy="no-referrer" sandbox="allow-scripts" src={src} />
}
