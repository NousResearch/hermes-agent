/** A provider's refusal of a synthesis request; `status` tells a rejected key (401/403) apart. */
export class TtsProviderError extends Error {
  readonly provider: string
  readonly status: number

  constructor(provider: string, status: number, detail: string) {
    super(`${provider} TTS error (HTTP ${status}): ${detail}`)
    this.name = 'TtsProviderError'
    this.provider = provider
    this.status = status
  }
}
