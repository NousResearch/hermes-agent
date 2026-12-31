/** The sender supplies a single HTTPS root. Paths, modes and discovery stay under Hermes control. */
export const importProtocols = {
  'openai-chat': 'Chat Completions',
  'openai-responses': 'Responses',
  'anthropic-messages': 'Anthropic Messages',
  'gemini-generate-content': 'Gemini generateContent'
} as const

export interface ProviderImport {
  baseUrl: string
  apiKey: string
  protocols: (keyof typeof importProtocols)[]
}

export function parseProviderImport(data: string): ProviderImport | null {
  if (!data || data.length > 4096 || !/^[A-Za-z0-9_-]+$/.test(data)) {
    return null
  }
  try {
    const bytes = Uint8Array.from(atob(data.replaceAll('-', '+').replaceAll('_', '/')), ch => ch.charCodeAt(0))
    const draft = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(bytes))
    if (!draft || Object.keys(draft).sort().join(',') !== 'apiKey,baseUrl,protocols') {
      return null
    }
    const { baseUrl, apiKey, protocols } = draft
    if (typeof apiKey !== 'string' || !/^[A-Za-z0-9._~-]{1,515}$/.test(apiKey)) {
      return null
    }
    if (typeof baseUrl !== 'string' || baseUrl.length > 1024) {
      return null
    }
    const server = new URL(baseUrl)
    if (
      server.protocol !== 'https:' ||
      server.username ||
      server.password ||
      server.href.replace(/\/+$/, '') !== baseUrl ||
      /[?#]|%2f|%5c/i.test(baseUrl)
    ) {
      return null
    }
    if (
      !Array.isArray(protocols) ||
      !protocols.length ||
      protocols.length > 4 ||
      new Set(protocols).size !== protocols.length ||
      !protocols.every(item => typeof item === 'string' && Object.hasOwn(importProtocols, item))
    ) {
      return null
    }
    return { baseUrl, apiKey, protocols }
  } catch {
    return null
  }
}
