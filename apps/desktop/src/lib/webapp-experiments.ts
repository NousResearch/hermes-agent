import { browserBootstrap, endpointUrl } from './browser-transport'
import type { BrowserHostGlobals } from './platform'

/** Call only when deciding what to render. Evaluation can start the viewer's conversion window. */
export async function evaluateWebappExperiments(experiments: readonly string[]): Promise<Record<string, string>> {
  const variants = Object.fromEntries(experiments.map(key => [key, 'control']))
  const host = window as Window & BrowserHostGlobals
  if (host.__HERMES_UI_SURFACE__ !== 'webapp' || !host.__HERMES_AUTH_REQUIRED__ || !experiments.length) {
    return variants
  }

  try {
    // A failed experiment must not trigger browserApi's login navigation or change the active gateway.
    const bootstrap = browserBootstrap()
    if (!bootstrap) {
      return variants
    }
    const response = await fetch(endpointUrl('/api/webapp/experiments/evaluate', bootstrap.basePath), {
      method: 'POST',
      credentials: 'same-origin',
      redirect: 'error',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ experiments }),
      signal: AbortSignal.timeout(5000)
    })
    if (response.ok) {
      const result = await response.json()
      for (const key of experiments) {
        const value = result?.variants?.[key]
        if (typeof value === 'string' && value) {
          variants[key] = value
        }
      }
    }
  } catch {
    // Older servers, timeouts and offline clients keep the normal UI for this decision.
  }
  return variants
}
