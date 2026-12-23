/**
 * The gateway endpoint contract, with no runtime imports: the main process (local-gateway.ts,
 * ssh-gateway-attach.ts) and modules the renderer's type check reaches (primary-remote-startup.ts)
 * share this one shape.
 */
export interface GatewayEndpoint {
  profile_id: string
  instance_id: string
  authority_epoch: number
  runtime_protocol: number
  api_origin: string
  capabilities: string[]
  supervisor: string
  /** Multiplexer home whose control socket answers for a served secondary; null when the profile owns its own. */
  control_home?: string | null
  /** Commit the owner booted from; null when it cannot name one (see `client_code_sha`). */
  code_sha?: string | null
  /** Set by Desktop, never by the gateway: `ssh` marks an endpoint another host advertised, whose
   *  `profile_id`, control socket and `api_origin` are that host's. Absent: this machine's gateway. */
  transport?: 'ssh'
  /** Set from `tickets --serve` hello when the host supports routing `interactive` tickets by profile. */
  interactive_profile_routing?: boolean
  /** Lowercase profile names served by this gateway instance, from `tickets --serve` hello. */
  served_profiles?: string[]
}
