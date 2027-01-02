/**
 * An SSH registry row annotated `agentToolsOnly` is a host with no Hermes gateway:
 * it can at most grant the agent's terminal/file tools (`device="<id>"`), and is never
 * an agent backend. Such rows stay in Settings → Machines but are excluded from every
 * agent surface and background dial.
 */
export function isAgentToolsOnlyConnection(
  connection: null | undefined | { agentToolsOnly?: boolean; kind?: string }
): boolean {
  return connection?.kind === 'ssh' && connection.agentToolsOnly === true
}
