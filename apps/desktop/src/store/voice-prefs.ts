import { atom, map, subscribeKeys } from 'nanostores'

import type { ResolvedOwner } from '@/api/client'
import { persistBoolean, readKey, storedBoolean } from '@/lib/storage'
import { DEFAULT_ENDPOINT_MAX_MS, DEFAULT_ENDPOINT_MS } from '@/lib/voice-endpointing'
import { LONG_REPLY_WORDS } from '@/lib/voice-reply-length'

// Desktop read-aloud is local; voice.auto_tts belongs to the messaging gateway.
const AUTO_SPEAK_KEY = 'hermes.desktop.autoSpeakReplies'
export const $autoSpeakReplies = atom<boolean>(storedBoolean(AUTO_SPEAK_KEY, false))
// Best-effort persistence must not give config refresh authority again.
let autoSpeakChosen = readKey(AUTO_SPEAK_KEY) !== null

/** Migrate the legacy value once without editing the backend configuration.
 *  Provisional: every client on this machine migrates from the same config, and
 *  a fresh browser's migrated value must not replace one the user chose in
 *  native Desktop in the machine's shared preferences (#145213). */
export function applyAutoSpeakFromConfig(config: { voice?: { auto_tts?: unknown } | null } | null | undefined) {
  if (config != null && !autoSpeakChosen) {
    storeAutoSpeak(Boolean(config.voice?.auto_tts), true)
  }
}

function storeAutoSpeak(enabled: boolean, provisional: boolean) {
  autoSpeakChosen = true
  persistBoolean(AUTO_SPEAK_KEY, enabled, { provisional })
  $autoSpeakReplies.set(enabled)
}

// Follow the toggle in every open window. The preference sync announces another
// window's change with a `storage` event; without this, turning read-aloud off
// in one window left every other window still speaking.
if (typeof window !== 'undefined') {
  window.addEventListener('storage', event => {
    if (event.key === AUTO_SPEAK_KEY) {
      autoSpeakChosen = event.newValue !== null
      $autoSpeakReplies.set(storedBoolean(AUTO_SPEAK_KEY, false))
    }
  })
}

// Backend default for `voice.stop_phrases` (DEFAULT_VOICE_STOP_PHRASES in
// speech/voice_mode_transcript.py), used until `/api/config/defaults` answers.
const BACKEND_DEFAULT_STOP_PHRASES: readonly string[] = ['stop']

// First configured `voice.stop_phrases` entry — drives the "Say "stop" to end
// the voice chat" notice shown when a voice conversation starts. `null` means
// the user disabled stop phrases (`stop_phrases: []`), so no notice is shown.
// Defaults to "stop" (the backend default) before config loads.
export const $voiceStopPhrase = atom<string | null>(BACKEND_DEFAULT_STOP_PHRASES[0])

/** How the desktop matcher should treat `voice.stop_phrases` (#117801). */
export type VoiceStopPhraseConfig =
  { mode: 'default' } | { mode: 'custom'; phrases: readonly string[] } | { mode: 'disabled' }

// Full matcher config — kept in sync with `$voiceStopPhrase` so the spoken
// stop recognizer honours the same list the notice advertises.
export const $voiceStopPhraseConfig = atom<VoiceStopPhraseConfig>({ mode: 'default' })

type ConfigPayload = Record<string, unknown> | { voice?: object | null } | null | undefined

function voiceValue(config: ConfigPayload, key: string): unknown {
  const voice = (config as { voice?: unknown } | null | undefined)?.voice

  return voice && typeof voice === 'object' ? (voice as Record<string, unknown>)[key] : undefined
}

/** Parse `voice.stop_phrases` like `_load_voice_stop_phrases`: a bare string
 *  counts as one phrase, non-text entries are skipped, and anything that is not
 *  a list or string (absent, null, a mapping) means "backend default" (`null`). */
function stopPhraseList(raw: unknown): string[] | null {
  const list = typeof raw === 'string' ? [raw] : Array.isArray(raw) ? raw : null

  return (
    list
      ?.filter(entry => typeof entry === 'string' || typeof entry === 'number')
      .map(entry => String(entry).trim())
      .filter(entry => entry.length > 0) ?? null
  )
}

function samePhrases(a: readonly string[], b: readonly string[]): boolean {
  return a.length === b.length && a.every((phrase, i) => phrase.toLowerCase() === b[i].toLowerCase())
}

/**
 * Seed the stop-phrase atoms from a loaded config payload (mount / refresh).
 *
 * `/api/config` merges DEFAULT_CONFIG, so an untouched install reports the
 * backend default (`["stop"]`) rather than omitting the key. Pass the
 * `/api/config/defaults` payload so that case keeps the built-in English
 * matcher list; only a list the user actually changed replaces it.
 */
export function applyVoiceStopPhraseFromConfig(config: ConfigPayload, defaults?: ConfigPayload) {
  const phrases = stopPhraseList(voiceValue(config, 'stop_phrases'))

  if (phrases === null) {
    // Key absent or malformed — backend default + built-in English matcher list.
    $voiceStopPhrase.set(BACKEND_DEFAULT_STOP_PHRASES[0])
    $voiceStopPhraseConfig.set({ mode: 'default' })

    return
  }

  const defaultPhrases = stopPhraseList(voiceValue(defaults, 'stop_phrases')) ?? BACKEND_DEFAULT_STOP_PHRASES

  $voiceStopPhrase.set(phrases[0] ?? null)
  $voiceStopPhraseConfig.set(
    phrases.length === 0
      ? { mode: 'disabled' }
      : samePhrases(phrases, defaultPhrases)
        ? { mode: 'default' }
        : { mode: 'custom', phrases }
  )
}

// `voice.barge_in` — whether talking over the reply interrupts playback,
// mirroring `_arm_barge_listener_if_enabled` (tui_gateway/methods_voice.py):
// armed unless the key is explicitly false. Absent/malformed → enabled.
export const $bargeInEnabled = atom<boolean>(true)

/** Seed the barge-in gate from a loaded config payload. */
export function applyBargeInEnabledFromConfig(config: ConfigPayload) {
  $bargeInEnabled.set(voiceValue(config, 'barge_in') !== false)
}

// `voice.barge_in_threshold_multiplier` — barge-in sensitivity shared with the
// CLI/TUI full-duplex listener. `null` = unset/invalid, so the monitor keeps its
// built-in trigger levels (same as the backend's `float(v or 0)` → default).
export const $bargeInThresholdMultiplier = atom<number | null>(null)

/** Seed the barge-in sensitivity from a loaded config payload. */
export function applyBargeInThresholdFromConfig(config: ConfigPayload) {
  const value = Number(voiceValue(config, 'barge_in_threshold_multiplier'))

  $bargeInThresholdMultiplier.set(Number.isFinite(value) && value > 0 ? value : null)
}

// `voice.silence_duration` (seconds) — how long the user must stay quiet
// before the conversation loop treats the utterance as finished. Documented
// default 3.0 (hermes_cli/config_defaults.py), honoured by the CLI/TUI/gateway
// capture paths (cli_voice_mixin.py, tui_gateway/methods_voice.py) but
// previously hardcoded to 1.25 s in the desktop renderer's mic loop, so a
// mid-thought pause cut the turn off and `hermes config set` had no effect.
// Stored in ms because that is what the loop's timers consume.
//
// `/api/config` merges DEFAULT_CONFIG, so an untouched install reports the
// backend default (3.0) rather than omitting the key; only a value the user
// actually changed (≠ the /api/config/defaults payload) overrides the
// desktop's tuned default — reading it unconditionally would triple the hold
// for everyone who never touched the key.
const DESKTOP_SILENCE_MS_DEFAULT = 1_250
const BACKEND_SILENCE_SECONDS_DEFAULT = 3.0

export const $voiceSilenceMs = atom<number>(DESKTOP_SILENCE_MS_DEFAULT)

// The same `voice.silence_duration` only when the user changed it: a fixed
// hold that overrides Voice Chat's adaptive end-of-turn timing. null = unset.
export const $voiceSilenceOverrideMs = atom<null | number>(null)

function silenceSeconds(raw: unknown): number | null {
  // `true` must not coerce to 1 s — YAML hands back a bare boolean for a typo'd value.
  const value = typeof raw === 'number' ? raw : typeof raw === 'boolean' ? NaN : Number(raw)

  return Number.isFinite(value) && value > 0 ? value : null
}

/** Seed the silence window from a loaded config payload (mount / refresh). */
export function applyVoiceSilenceMsFromConfig(config: ConfigPayload, defaults?: ConfigPayload) {
  const seconds = silenceSeconds(voiceValue(config, 'silence_duration'))
  const defaultSeconds = silenceSeconds(voiceValue(defaults, 'silence_duration')) ?? BACKEND_SILENCE_SECONDS_DEFAULT
  const override = seconds !== null && seconds !== defaultSeconds ? seconds * 1_000 : null

  $voiceSilenceOverrideMs.set(override)
  $voiceSilenceMs.set(override ?? DESKTOP_SILENCE_MS_DEFAULT)
}

// `voice.endpoint_ms` / `voice.endpoint_max_ms`: Voice Chat's adaptive
// end-of-turn hold while live STT runs (lib/voice-endpointing.ts).
export const $voiceEndpointMs = atom<number>(DEFAULT_ENDPOINT_MS)
export const $voiceEndpointMaxMs = atom<number>(DEFAULT_ENDPOINT_MAX_MS)

function positiveMs(raw: unknown, fallback: number): number {
  const value = typeof raw === 'number' ? raw : typeof raw === 'boolean' ? NaN : Number(raw)

  return Number.isFinite(value) && value > 0 ? value : fallback
}

/** Seed the adaptive endpoint holds from a loaded config payload. */
export function applyVoiceEndpointFromConfig(config: ConfigPayload) {
  $voiceEndpointMs.set(positiveMs(voiceValue(config, 'endpoint_ms'), DEFAULT_ENDPOINT_MS))
  $voiceEndpointMaxMs.set(positiveMs(voiceValue(config, 'endpoint_max_ms'), DEFAULT_ENDPOINT_MAX_MS))
}

// `voice.input_device` — the microphone the voice capture paths record from.
// The CLI/TUI voice mode honours it as a PortAudio device number or a name
// fragment; Desktop matches the browser-listed device by exact ID or by part
// of its name (lib/voice-input-device.ts). A numeric device index is
// CLI/TUI-only and never matches here. null (unset, or unmatched at capture
// time) = the system default input.
export const $voiceInputDevice = atom<string | null>(null)

/** Seed the voice input device from a loaded config payload. */
export function applyVoiceInputDeviceFromConfig(config: ConfigPayload) {
  const raw = voiceValue(config, 'input_device')

  $voiceInputDevice.set(typeof raw === 'string' && raw.trim() !== '' ? raw.trim() : null)
}

const DEFAULT_MAX_RECORDING_SECONDS = 120
// The last cap each recording owner (connection + profile) reported. A take
// starts on it while that owner's config is re-read, so a failed read never
// drops a known longer (or unlimited) cap back to the default.
const $recordingCaps = map<Record<string, number>>({})

const recordingCapKey = (owner: ResolvedOwner) => JSON.stringify([owner.connectionId, owner.profile])

/** Parse `voice.max_recording_seconds` like the CLI and TUI recorders: an
 *  explicit number <= 0 is `0` (no cap); absent or non-numeric is 120 s. */
export function voiceMaxRecordingSecondsFromConfig(config: ConfigPayload): number {
  const value = voiceValue(config, 'max_recording_seconds')

  if (typeof value !== 'number' || !Number.isFinite(value)) {
    return DEFAULT_MAX_RECORDING_SECONDS
  }

  return value > 0 ? value : 0
}

/** Note the cap an owner's loaded config reports, and return it. */
export function rememberVoiceMaxRecordingSeconds(owner: ResolvedOwner, config: ConfigPayload): number {
  const seconds = voiceMaxRecordingSecondsFromConfig(config)

  $recordingCaps.setKey(recordingCapKey(owner), seconds)

  return seconds
}

/** The owner's last known cap (`0` = none), else the 120 s default. */
export function knownVoiceMaxRecordingSeconds(owner: ResolvedOwner): number {
  return $recordingCaps.get()[recordingCapKey(owner)] ?? DEFAULT_MAX_RECORDING_SECONDS
}

/** Report the current limit immediately and any changes for this owner during a take. */
export function subscribeVoiceRecordingCap(owner: ResolvedOwner, apply: (seconds: number) => void) {
  const key = recordingCapKey(owner)

  return subscribeKeys($recordingCaps, [key], caps => apply(caps[key] ?? DEFAULT_MAX_RECORDING_SECONDS))
}

// `voice.long_reply_words` — words of an ordinary reply the voice reads before
// pointing to the chat (lib/voice-reply-length.ts); `0` reads the whole answer.
// Absent or malformed → the backend default (60).
export const $voiceLongReplyWords = atom<number>(LONG_REPLY_WORDS)

/** Seed the spoken-reply word cap from a loaded config payload. */
export function applyVoiceLongReplyWordsFromConfig(config: ConfigPayload) {
  const value = voiceValue(config, 'long_reply_words')
  const words = typeof value === 'number' && Number.isFinite(value) ? Math.floor(value) : NaN

  $voiceLongReplyWords.set(Number.isFinite(words) && words >= 0 ? words : LONG_REPLY_WORDS)
}

// `voice.thinking_sound` — ambient bubble blips while the agent works during a
// voice conversation (default on, matching the backend default).
export const $thinkingSoundEnabled = atom<boolean>(true)

/** Seed the thinking-sound gate from a loaded config payload. */
export function applyThinkingSoundFromConfig(
  config: { voice?: { thinking_sound?: unknown } | null } | null | undefined
) {
  $thinkingSoundEnabled.set(config?.voice?.thinking_sound !== false)
}

/** Persist even an unchanged value, so migrating false is also one-time. */
export async function setAutoSpeakReplies(enabled: boolean): Promise<void> {
  storeAutoSpeak(enabled, false)
}
