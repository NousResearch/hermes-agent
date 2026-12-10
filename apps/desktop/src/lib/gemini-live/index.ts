/**
 * Gemini Live voice transport for the full-duplex voice chat.
 *
 * - `session`: `GeminiLiveSession`, the `LiveVoiceTransport` that talks to Google with a backend-minted token.
 * - `protocol`: wire messages, server-frame decoding, close classification and the Hermes result fence.
 * - `delegation-bridge`: the `delegate_to_hermes` call bookkeeping and idle-gated result delivery.
 * - `turn-state`: model-turn flags (active, working, paused, suppressing) and their watchdogs.
 * - `transcript-pacer`: coalesces transcript deltas into paced UI updates.
 * - `uplink`: microphone backpressure, control-frame priority and the half-duplex echo gate.
 *
 * Internal to the session (not exported): `connection` (serving socket, replacement and resume handles),
 * `handoff` (goAway retry policy), `socket`, `session-audio` (audio graph and its rebuild), `frame-dispatch`
 * (ordered frame decoding) and `reply-output` (reply playback and the speaking pill).
 */

export * from './delegation-bridge'
export * from './protocol'
export { type GeminiLiveDeps, GeminiLiveSession } from './session'
export * from './transcript-pacer'
export * from './turn-state'
export * from './uplink'
