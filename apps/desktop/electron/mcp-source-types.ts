/** Sanitized Desktop MCP preview descriptors. */
export type LocalMcpSource = 'cursor' | 'claude-desktop' | 'claude-code-export' | 'codex-export' | 'hermes-profile-export' | 'advertised-manifest' | 'running'
export interface LocalMcpDiscoveryTarget {
  connectionId: 'local'
  profile: string
}
export type ImportedMcpPolicy = {
  tools?: { include?: string[]; exclude?: string[]; resources: boolean; prompts: boolean }
  connect_timeout?: number
  timeout?: number
}
export interface LocalMcpCandidate {
  name: string
  config: ({ command: string; args: string[] } | { url: string; transport?: 'sse' }) & ImportedMcpPolicy
}
export interface LocalMcpPreview {
  candidates: LocalMcpCandidate[]
  skipped: number
}
export type LocalMcpDiscoveryResult =
  | { status: 'ok'; source: LocalMcpSource; candidates: LocalMcpCandidate[]; skipped: number }
  | { status: 'cancelled' | 'unavailable' | 'refused' }
