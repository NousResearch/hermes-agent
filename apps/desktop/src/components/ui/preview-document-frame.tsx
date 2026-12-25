import { type IframeHTMLAttributes, type RefObject, useCallback, useLayoutEffect, useRef } from 'react'

import { browserBootstrap, endpointUrl } from '@/lib/browser-transport'
import { isBrowserHostedDesktop } from '@/lib/platform'

interface PreviewDocumentFrameProps extends IframeHTMLAttributes<HTMLIFrameElement> {
  frameRef?: RefObject<HTMLIFrameElement | null>
  srcDoc: string
}

// A shell can load before React attaches its ref/effects (a hidden Activity),
// or an ancestor can stop the load event. Record it at document capture so
// a reveal can start the shell without reloading an already-running preview.
const shellLoads = new WeakMap<HTMLIFrameElement, Event>()
const shellSends = new WeakMap<HTMLIFrameElement, () => void>()
let listening = false

function recordShellLoad(frame: HTMLIFrameElement, event: Event) {
  if (shellLoads.get(frame) === event) {
    return
  }

  shellLoads.set(frame, event)
  shellSends.get(frame)?.()
}

function listenForPreviewShells() {
  if (listening) {
    return
  }

  listening = true
  document.addEventListener(
    'load',
    event => {
      const frame = event.target

      if (frame instanceof HTMLIFrameElement && frame.hasAttribute('data-preview-shell')) {
        recordShellLoad(frame, event)
      }
    },
    true
  )
}

interface SentDocument {
  load: Event
  html: string
  scripts: boolean
}

/** A served preview gets its own CSP; srcdoc would inherit the renderer's. */
export function PreviewDocumentFrame({ frameRef, srcDoc, sandbox, ...props }: PreviewDocumentFrameProps) {
  const localFrame = useRef<HTMLIFrameElement>(null)
  const frame = frameRef ?? localFrame
  const browser = isBrowserHostedDesktop()
  const src = browser ? endpointUrl('/assets/webapp-preview.html', browserBootstrap()?.basePath || '').href : undefined
  const scripts = sandbox === 'allow-scripts'
  const lastDocument = useRef<SentDocument | null>(null)

  if (browser) {
    // Before the first commit, including a frame mounted hidden.
    listenForPreviewShells()
  }

  const send = useCallback(
    (node: HTMLIFrameElement) => {
      const load = shellLoads.get(node)
      const target = node.contentWindow

      if (
        !load ||
        !target ||
        (lastDocument.current?.load === load &&
          lastDocument.current.html === srcDoc &&
          lastDocument.current.scripts === scripts)
      ) {
        return
      }

      target.postMessage({ type: 'hermes-preview-document', html: srcDoc, scripts }, '*')
      lastDocument.current = { load, html: srcDoc, scripts }
    },
    [srcDoc, scripts]
  )

  useLayoutEffect(() => {
    const node = frame.current

    if (!browser || !node) {
      return
    }

    shellSends.set(node, () => send(node))
    send(node)

    return () => {
      shellSends.delete(node)
    }
  }, [browser, frame, send, src])

  if (!browser) {
    return <iframe {...props} ref={frame} sandbox={sandbox} srcDoc={srcDoc} />
  }

  return (
    <iframe
      {...props}
      data-preview-shell=""
      key={src}
      onLoad={event => recordShellLoad(event.currentTarget, event.nativeEvent)}
      ref={frame}
      referrerPolicy="no-referrer"
      sandbox="allow-scripts"
      src={src}
    />
  )
}
