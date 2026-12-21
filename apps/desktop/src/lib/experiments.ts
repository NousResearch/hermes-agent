import { browserBootstrap, endpointUrl } from './browser-transport'
import { type BrowserHostGlobals, isBrowserHostedDesktop } from './platform'

const path = '/api/webapp/experiments/evaluate'

async function requestVariants(experiments: readonly string[]) {
  const host = window as Window & BrowserHostGlobals
  if (host.__HERMES_UI_SURFACE__ === 'webapp') {
    if (!host.__HERMES_AUTH_REQUIRED__) {
      return
    }
    // Keep this on the page host. browserApi can navigate to login on failure.
    const bootstrap = browserBootstrap()
    if (!bootstrap) {
      return
    }
    const response = await fetch(endpointUrl(path, bootstrap.basePath), {
      method: 'POST',
      credentials: 'same-origin',
      redirect: 'error',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ experiments }),
      signal: AbortSignal.timeout(5000)
    })
    if (response.ok) {
      return (await response.json()).variants as Record<string, unknown>
    }
  } else if (!isBrowserHostedDesktop() && window.hermesDesktop) {
    // Never ask a selected remote machine for its owner's assignment.
    const result = await window.hermesDesktop.api<{ variants: Record<string, unknown> }>({
      path,
      method: 'POST',
      body: { experiments },
      connectionId: 'local',
      passive: true,
      timeoutMs: 5000
    })
    return result.variants
  }
}

/** Call only when deciding what to render. Evaluation can start the viewer's conversion window. */
export async function evaluateExperiments(experiments: readonly string[]): Promise<Record<string, string>> {
  const variants = Object.fromEntries(experiments.map(key => [key, 'control']))
  if (!experiments.length) {
    return variants
  }
  try {
    const values = await requestVariants(experiments)
    for (const key of experiments) {
      const value = values?.[key]
      if (typeof value === 'string' && value) {
        variants[key] = value
      }
    }
  } catch {
    // Older servers, timeouts and offline clients keep the normal UI for this decision.
  }
  return variants
}
