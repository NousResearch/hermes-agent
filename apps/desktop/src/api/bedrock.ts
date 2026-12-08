import { capabilityScoped, hermesApi, type ProfileScope } from './client'

export type BedrockSignInMethod = 'access_keys' | 'api_key' | 'profile'

export interface BedrockStatus {
  /** The sign-in this Hermes profile has saved, or null. */
  method: BedrockSignInMethod | null
  profile: string
  /** Profile names found in the backend host's ~/.aws. */
  profiles: string[]
  region: string
}

export interface BedrockSignIn {
  method: BedrockSignInMethod
  region: string
  access_key_id?: string
  api_key?: string
  aws_profile?: string
  secret_access_key?: string
  session_token?: string
}

export interface BedrockConnectResult {
  ok: boolean
  /** Why the sign-in was refused (`ok: false`). */
  message: string
  /** Saved, with something the user should know. */
  warning: string
  /** The model to offer on the confirm screen. */
  model: string
}

// The first connect installs the AWS and Claude SDKs into the backend.
const CONNECT_TIMEOUT_MS = 10 * 60 * 1000

export function getBedrockStatus(scope?: ProfileScope): Promise<BedrockStatus> {
  return hermesApi<BedrockStatus>({ ...capabilityScoped(scope), path: '/api/providers/bedrock' })
}

export function connectBedrock(signIn: BedrockSignIn, scope?: ProfileScope): Promise<BedrockConnectResult> {
  return hermesApi<BedrockConnectResult>({
    ...capabilityScoped(scope),
    body: signIn,
    method: 'POST',
    path: '/api/providers/bedrock',
    timeoutMs: CONNECT_TIMEOUT_MS
  })
}

export function disconnectBedrock(scope?: ProfileScope): Promise<{ ok: boolean }> {
  return hermesApi<{ ok: boolean }>({ ...capabilityScoped(scope), method: 'DELETE', path: '/api/providers/bedrock' })
}
