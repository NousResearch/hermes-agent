export { type AttachOptions, type Grant, hermesAttach } from './attach.js'
/** `@nousresearch/hermes-client`: the supported TypeScript client for a local Hermes gateway. */
export {
  type ApprovalChoice,
  type ApprovalRequest,
  type ConnectionEvent,
  HermesClient,
  type HermesClientOptions,
  type RunOptions,
  Thread,
  type TurnResult
} from './client.js'
export { COMPATIBILITY, type CompatibilityRow, incompatibility, SUPPORTED } from './compatibility.js'
export { AttachError, IncompatibleGatewayError, LostTurnError, ProfileMismatchError } from './errors.js'
