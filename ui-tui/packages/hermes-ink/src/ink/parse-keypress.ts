/**
 * Keyboard input parser - converts terminal input to key events
 *
 * Uses the termio tokenizer for escape sequence boundary detection,
 * then interprets sequences as keypresses.
 */
import { Buffer } from 'buffer'

import { PASTE_END, PASTE_START } from './termio/csi.js'
import { createTokenizer, type Tokenizer } from './termio/tokenize.js'

// eslint-disable-next-line no-control-regex
const META_KEY_CODE_RE = /^(?:\x1b)([a-zA-Z0-9])$/

const FN_KEY_RE =
  // eslint-disable-next-line no-control-regex
  /^(?:\x1b+)(O|N|\[|\[\[)(?:(\d+)(?:;(\d+))?([~^$])|(?:1;)?(\d+)?([a-zA-Z]))/

// CSI u (kitty keyboard protocol): ESC [ codepoint [:shifted[:base]] [; modifier[:event]] u
// Example: ESC[13;2u = Shift+Enter, ESC[27u = Escape (no modifiers),
// ESC[1089::99;5u = Ctrl+С on a Russian layout whose base-layout key is c.
// Modifier is optional - when absent, defaults to 1 (no modifiers). The
// shifted/base alternates come from the "report alternate keys" flag.
// eslint-disable-next-line no-control-regex
const CSI_U_RE = /^\x1b\[(\d+)(?::(\d*)(?::(\d+))?)?(?:;(\d+)(?::\d+)?)?u/

// xterm modifyOtherKeys: ESC [ 27 ; modifier ; keycode ~
// Example: ESC[27;2;13~ = Shift+Enter. Emitted by Ghostty/tmux/xterm when
// modifyOtherKeys=2 is active or via user keybinds, typically over SSH where
// TERM sniffing misses Ghostty and we never push Kitty keyboard mode.
// Note param order is reversed vs CSI u (modifier first, keycode second).
// eslint-disable-next-line no-control-regex
const MODIFY_OTHER_KEYS_RE = /^\x1b\[27;(\d+);(\d+)~/

// -- Terminal response patterns (inbound sequences from the terminal itself) --
// DECRPM: CSI ? Ps ; Pm $ y  — response to DECRQM (request mode)
// eslint-disable-next-line no-control-regex
const DECRPM_RE = /^\x1b\[\?(\d+);(\d+)\$y$/
// DA1: CSI ? Ps ; ... c  — primary device attributes response
// eslint-disable-next-line no-control-regex
const DA1_RE = /^\x1b\[\?([\d;]*)c$/
// DA2: CSI > Ps ; ... c  — secondary device attributes response
// eslint-disable-next-line no-control-regex
const DA2_RE = /^\x1b\[>([\d;]*)c$/
// Kitty keyboard flags: CSI ? flags u  — response to CSI ? u query
// (private ? marker distinguishes from CSI u key events)
// eslint-disable-next-line no-control-regex
const KITTY_FLAGS_RE = /^\x1b\[\?(\d+)u$/
// Color-scheme update notice: CSI ? 997 ; 1 (dark) | 2 (light) n — sent
// unprompted while DEC mode 2031 is set, and as the answer to CSI ? 996 n.
// eslint-disable-next-line no-control-regex
const COLOR_SCHEME_RE = /^\x1b\[\?997;(\d+)n$/
// Cursor position report: CSI [?] row ; col R
// DECXCPR (CSI ? row;col R) is unambiguous and always matched.
// Standard DSR (CSI row;col R, no ?) is also matched, but only when
// row > 1 — modified F3 keys use CSI 1;modifier R (Shift+F3 = CSI 1;2 R,
// Ctrl+F3 = CSI 1;5 R, etc.), and F3 always has row 1. Reports at row 1
// without the ? marker fall through to parseKeypress to preserve F3.
// eslint-disable-next-line no-control-regex
const CURSOR_POSITION_RE = /^\x1b\[(\??)(\d+);(\d+)R$/
// OSC response: OSC code ; data (BEL|ST)
// eslint-disable-next-line no-control-regex
const OSC_RESPONSE_RE = /^\x1b\](\d+);(.*?)(?:\x07|\x1b\\)$/s
// XTVERSION: DCS > | name ST  — terminal name/version string (answer to CSI > 0 q).
// xterm.js replies "xterm.js(X.Y.Z)"; Ghostty, kitty, iTerm2, etc. reply with
// their own name. Unlike TERM_PROGRAM, this survives SSH since the query/reply
// goes through the pty, not the environment.
// eslint-disable-next-line no-control-regex
const XTVERSION_RE = /^\x1bP>\|(.*?)(?:\x07|\x1b\\)$/s
// SGR mouse event: CSI < button ; col ; row M (press) or m (release)
// Button codes: 64=wheel-up, 65=wheel-down (0x40 | wheel-bit).
// Button 32=left-drag (0x20 | motion-bit). Plain 0/1/2 = left/mid/right click.
// eslint-disable-next-line no-control-regex
const SGR_MOUSE_RE = /^\x1b\[<(\d+);(\d+);(\d+)([Mm])$/

function createPasteKey(content: string): ParsedKey {
  return {
    kind: 'key',
    name: '',
    fn: false,
    ctrl: false,
    meta: false,
    shift: false,
    option: false,
    super: false,
    sequence: content,
    raw: content,
    isPasted: true
  }
}

/** DECRPM status values (response to DECRQM) */
export const DECRPM_STATUS = {
  NOT_RECOGNIZED: 0,
  SET: 1,
  RESET: 2,
  PERMANENTLY_SET: 3,
  PERMANENTLY_RESET: 4
} as const

/**
 * A response sequence received from the terminal (not a keypress).
 * Emitted in answer to queries like DECRQM, DA1, OSC 11, etc.
 */
export type TerminalResponse =
  /** DECRPM: answer to DECRQM (request DEC private mode status) */
  | { type: 'decrpm'; mode: number; status: number }
  /** DA1: primary device attributes (used as a universal sentinel) */
  | { type: 'da1'; params: number[] }
  /** DA2: secondary device attributes (terminal version info) */
  | { type: 'da2'; params: number[] }
  /** Kitty keyboard protocol: current flags (answer to CSI ? u) */
  | { type: 'kittyKeyboard'; flags: number }
  /** Color-scheme notice (DEC mode 2031): the terminal theme is now dark/light */
  | { type: 'colorScheme'; dark: boolean }
  /** DSR: cursor position report (answer to CSI 6 n) */
  | { type: 'cursorPosition'; row: number; col: number }
  /** OSC response: generic operating-system-command reply (e.g. OSC 11 bg color) */
  | { type: 'osc'; code: number; data: string }
  /** XTVERSION: terminal name/version string (answer to CSI > 0 q).
   *  Example values: "xterm.js(5.5.0)", "ghostty 1.2.0", "iTerm2 3.6". */
  | { type: 'xtversion'; name: string }

/**
 * Try to recognize a sequence token as a terminal response.
 * Returns null if the sequence is not a known response pattern
 * (i.e. it should be treated as a keypress).
 *
 * These patterns are syntactically distinguishable from keyboard input —
 * no physical key produces CSI ? ... c or CSI ? ... $ y, so they can be
 * safely parsed out of the input stream at any time.
 */
function parseTerminalResponse(s: string): TerminalResponse | null {
  // CSI-prefixed responses
  if (s.startsWith('\x1b[')) {
    let m: RegExpExecArray | null

    if ((m = DECRPM_RE.exec(s))) {
      return {
        type: 'decrpm',
        mode: parseInt(m[1]!, 10),
        status: parseInt(m[2]!, 10)
      }
    }

    if ((m = DA1_RE.exec(s))) {
      return { type: 'da1', params: splitNumericParams(m[1]!) }
    }

    if ((m = DA2_RE.exec(s))) {
      return { type: 'da2', params: splitNumericParams(m[1]!) }
    }

    if ((m = KITTY_FLAGS_RE.exec(s))) {
      return { type: 'kittyKeyboard', flags: parseInt(m[1]!, 10) }
    }

    if ((m = COLOR_SCHEME_RE.exec(s))) {
      return { type: 'colorScheme', dark: m[1] === '1' }
    }

    if ((m = CURSOR_POSITION_RE.exec(s))) {
      const hasPrivateMarker = m[1] === '?'
      const row = parseInt(m[2]!, 10)

      // Without the DEC-private '?' marker, CSI row;col R is ambiguous with
      // modified F3 keys (Shift+F3 = CSI 1;2 R, etc.). F3 always uses row 1,
      // so only treat the standard form as a cursor position report when
      // row > 1. Row <= 1 reports without '?' fall through to parseKeypress:
      // row 1 preserves F3, and row 0 is an invalid DSR report (terminal
      // coordinates are 1-indexed) that should remain unclassified.
      if (!hasPrivateMarker && row <= 1) {
        return null
      }

      return {
        type: 'cursorPosition',
        row,
        col: parseInt(m[3]!, 10)
      }
    }

    return null
  }

  // OSC responses (e.g. OSC 11 ; rgb:... for bg color query)
  if (s.startsWith('\x1b]')) {
    const m = OSC_RESPONSE_RE.exec(s)

    if (m) {
      return { type: 'osc', code: parseInt(m[1]!, 10), data: m[2]! }
    }
  }

  // DCS responses (e.g. XTVERSION: DCS > | name ST)
  if (s.startsWith('\x1bP')) {
    const m = XTVERSION_RE.exec(s)

    if (m) {
      return { type: 'xtversion', name: m[1]! }
    }
  }

  return null
}

function splitNumericParams(params: string): number[] {
  if (!params) {
    return []
  }

  return params.split(';').map(p => parseInt(p, 10))
}

// A text token can carry stray control bytes fused with printable input —
// most commonly when a third-party IME (Vietnamese Telex via OpenKey/Unikey/
// EVKey, etc.) recomposes a syllable by emitting an erase control byte
// immediately followed by the finished character(s) in a single stdin read
// (e.g. "\x7fô", "ab\bç"). parseKeypress only recognizes a control key when
// the WHOLE string is exactly that control byte, so a mixed chunk falls
// through every branch and returns name:"" with a non-printable sequence,
// which the composer's PRINTABLE gate then discards — taking the surrounding
// letters down with it. Split the token so every control byte becomes its own
// keypress and the printable runs between them survive.
//
// CR (\r) and LF (\n) are deliberately NOT treated as split points: a lone
// Enter already arrives as its own read, while a newline embedded in a text
// token only happens for non-bracketed paste, where peeling it into a
// `return` keypress would prematurely submit the composer. Leaving them in
// the token preserves the existing paste/return handling byte-for-byte.
function isControlChar(ch: string): boolean {
  const code = ch.charCodeAt(0)

  if (code === 0x0a || code === 0x0d) {
    return false
  }

  return code < 0x20 || code === 0x7f
}

function parseTextKeypresses(text: string): ParsedKey[] {
  const keys: ParsedKey[] = []
  let textStart = 0

  for (let i = 0; i < text.length; i++) {
    const ch = text[i]!

    if (!isControlChar(ch)) {
      continue
    }

    if (i > textStart) {
      keys.push(parseKeypress(text.slice(textStart, i)))
    }

    keys.push(parseKeypress(ch))
    textStart = i + 1
  }

  if (textStart < text.length) {
    keys.push(parseKeypress(text.slice(textStart)))
  }

  return keys
}

export type KeyParseState = {
  mode: 'NORMAL' | 'IN_PASTE'
  incomplete: string
  pasteBuffer: string
  // CR held back from the end of a single-line read; see BURST_END_QUIET_MS.
  pendingReturn?: boolean
  // Trailing bytes of a read that cut a UTF-8 sequence in half (Buffer
  // reads only; setEncoding('utf8') stdin never exposes partial sequences —
  // Node's StringDecoder reassembles them). Held until the next read or the
  // input-idle flush, then decoded like any other text run.
  _utf8Tail?: Buffer
  // The held CR was armed by a read that followed the previous read at human
  // keystroke cadence (small chunk, spaced apart). A human Enter must submit
  // even when the typist continues within the quiet window; scripted/paste
  // writers (cold start, or large back-to-back chunks) keep split-paste
  // behavior. See HUMAN_READ_GAP_MS / HUMAN_READ_MAX_BYTES.
  pendingReturnHumanish?: boolean
  // Arrival metadata of the previous read, for the human-cadence test.
  lastReadAt?: number
  lastReadSize?: number
  // Last read of a non-bracketed paste burst: a read that carried a line break
  // as text, or any read that followed one without input going quiet.
  pasteBurstAt?: number
  // Internal tokenizer instance
  _tokenizer?: Tokenizer
}

export const INITIAL_STATE: KeyParseState = {
  mode: 'NORMAL',
  incomplete: '',
  pasteBuffer: ''
}

// A read that is one line of text ending in CR is either a scripted `text` +
// Enter write (`tmux send-keys 'text' Enter`, a PTY write of `text\r`) or the
// first chunk of a non-bracketed paste split across reads. The CR is held for
// this long: a flush with nothing else read turns it into `return` (submit);
// any read inside the window makes it paste content. Once a read carried a
// pasted line break, a read ending in CR is the tail of that paste and stays
// content until input has been quiet for this long, however many reads the
// paste spans; a read that is only a CR is held there too, since a paste can be
// split on either side of a line break. Mirrors hermes_cli/cli_enter_burst.py.
export const BURST_END_QUIET_MS = 250

// A read is human-cadence when it followed the previous read at least this
// long after and was no larger than this. Humans type a few characters at
// keystroke tempo; scripted writers dump large chunks back-to-back or
// cold-start with no prior read at all. See pendingReturnHumanish.
const HUMAN_READ_GAP_MS = 12
const HUMAN_READ_MAX_BYTES = 16

interface TextBurst {
  pendingReturn: boolean
  pendingReturnHumanish?: boolean
  pasteBurstAt: number
  prevReadAt?: number
  prevReadSize?: number
}

// A CR held from the previous read: a flush (or an escape sequence, which is
// no paste chunk) releases it as `return`; a paste-sized text read inside the
// window takes it as the line break of a split paste. A keystroke-sized read
// releases it too -- see resumeHeldReturn.
function resumeHeldReturn(
  prevState: KeyParseState,
  input: string,
  isFlush: boolean,
  now: number
): [ParsedKey[], string] {
  if (!prevState.pendingReturn) {
    return [[], input]
  }

  // A flush (or an escape sequence, which is no paste chunk) releases the
  // held Enter as `return`. So does a human-cadence context: fast typists who
  // keep typing right after Enter keep their Enter as a submit, because
  // humans do not produce multi-line paste content in spaced single-keystroke
  // reads. Scripted writes (cold start, large back-to-back chunks) keep the
  // split-paste hold.
  //
  // The follow-up read itself has the last word. Split-paste content arrives
  // in paste-sized chunks; even when a short non-bracketed paste splits into
  // keystroke-sized lines, kernel/PTY relay delivery keeps those reads under
  // HUMAN_READ_GAP_MS of each other. A read that is keystroke-sized AND
  // arrives at human spacing -- at least HUMAN_READ_GAP_MS after the arming
  // read (keystroke tempo, not relay speed) but strictly inside the quiet
  // window (a gap at the boundary is a stalled event loop or a trickle, not
  // typing) -- is indistinguishable from a typist resuming after Enter, no
  // matter how the CR was armed (a large preceding read or a cold start can
  // defeat the human-cadence test alone), so it releases the Enter. Fusing a
  // CR into such a read emits one text token carrying \r, which the composer
  // routes through the bracketed-paste path: chip-spaced phantom spaces
  // mid-word, a space after '/' when typing paths, and the cursor desync
  // that follows.
  const followUpGap = now - (prevState.lastReadAt ?? Number.NEGATIVE_INFINITY)

  const keystrokeSized =
    !isFlush &&
    input.length > 0 &&
    input.length <= HUMAN_READ_MAX_BYTES &&
    followUpGap >= HUMAN_READ_GAP_MS &&
    followUpGap < BURST_END_QUIET_MS

  if (isFlush || input.startsWith('\x1b') || prevState.pendingReturnHumanish || keystrokeSized) {
    return [[parseKeypress('\r')], input]
  }

  return [[], '\r' + input]
}

// Any read inside the quiet window keeps a paste burst alive, so a paste that
// spans many reads ends only once input goes quiet.
function extendPasteBurst(pasteBurstAt: number, isFlush: boolean, now: number): number {
  return !isFlush && now - pasteBurstAt < BURST_END_QUIET_MS ? now : pasteBurstAt
}

// `tailOfRead`: the last token of the read, with no escape sequence buffered.
function parseTextToken(text: string, burst: TextBurst, tailOfRead: boolean, now: number): ParsedKey[] {
  const body = text.slice(0, -1)
  const singleLineEndingInCr = Boolean(body) && text.endsWith('\r') && !/[\r\n]/.test(body)

  if (tailOfRead && singleLineEndingInCr && now - burst.pasteBurstAt >= BURST_END_QUIET_MS) {
    burst.pendingReturn = true
    // Human-cadence Enter (previous read was a small, spaced keystroke
    // burst) must submit even when the typist continues within the quiet
    // window; cold starts and scripted dumps keep split-paste handling.
    burst.pendingReturnHumanish =
      burst.prevReadAt !== undefined &&
      now - burst.prevReadAt >= HUMAN_READ_GAP_MS &&
      (burst.prevReadSize ?? Infinity) <= HUMAN_READ_MAX_BYTES

    return parseTextKeypresses(body)
  }

  if (tailOfRead && text === '\r' && now - burst.pasteBurstAt < BURST_END_QUIET_MS) {
    burst.pendingReturn = true

    return []
  }

  if (text.length > 1 && /[\r\n]/.test(text)) {
    burst.pasteBurstAt = now
  }

  return parseTextKeypresses(text)
}

function inputToString(input: Buffer | string): string {
  if (Buffer.isBuffer(input)) {
    if (input[0]! > 127 && input[1] === undefined) {
      ;(input[0] as unknown as number) -= 128

      return '\x1b' + String(input)
    } else {
      return String(input)
    }
  } else if (input !== undefined && typeof input !== 'string') {
    return String(input)
  } else if (!input) {
    return ''
  } else {
    return input
  }
}

// Split off a trailing incomplete UTF-8 sequence so it can be held until the
// next read. Only the LAST bytes can be incomplete: scan back at most 3 bytes
// for the lead byte of the final sequence. Dangling continuation bytes with no
// lead byte in range are genuinely invalid — they pass through and decode to
// U+FFFD exactly as String(buffer) would.
function splitIncompleteUtf8(buf: Buffer): [complete: Buffer, tail: Buffer] {
  const len = buf.length

  for (let back = 1; back <= Math.min(3, len); back++) {
    const b = buf[len - back]!

    if (b >= 0xc0) {
      const need = b >= 0xf0 ? 4 : b >= 0xe0 ? 3 : 2

      return back < need ? [buf.subarray(0, len - back), buf.subarray(len - back)] : [buf, buf.subarray(len)]
    }

    if (b < 0x80) {
      break
    }
  }

  return [buf, buf.subarray(len)]
}

// Decode one read with UTF-8 reassembly for byte reads (Buffer stdin). A
// multibyte character cut in half by a read boundary (ConPTY-style arbitrary
// chunking) holds its trailing partial sequence until the next read or the
// input-idle flush — mirroring how tokenizer.buffer() reassembles escape
// sequences. String reads (setEncoding('utf8') stdin) never expose partial
// sequences: Node's StringDecoder already reassembles them upstream.
function decodeReadWithUtf8Tail(prevState: KeyParseState, input: Buffer | string | null): [string, Buffer | undefined] {
  if (Buffer.isBuffer(input)) {
    const merged = prevState._utf8Tail ? Buffer.concat([prevState._utf8Tail, input]) : input
    const [complete, rest] = splitIncompleteUtf8(merged)

    return [inputToString(complete), rest.length > 0 ? rest : undefined]
  }

  if (input === null) {
    // A held partial never completed: decode it as if it had arrived whole
    // (inputToString still applies the lone-high-byte Alt rule, preserving
    // legacy Meta+high-ASCII input on terminals that send it that way).
    return [prevState._utf8Tail ? inputToString(prevState._utf8Tail) : '', undefined]
  }

  return [inputToString(input), prevState._utf8Tail]
}

function createTextBurst(prevState: KeyParseState, isFlush: boolean): TextBurst {
  return {
    pendingReturn: false,
    pasteBurstAt: prevState.pasteBurstAt ?? -Infinity,
    prevReadAt: isFlush ? undefined : prevState.lastReadAt,
    prevReadSize: isFlush ? undefined : prevState.lastReadSize
  }
}

// Arrival metadata carried into the next state. A flush does not advance the
// human-cadence window (no bytes arrived); a real read records its size and
// arrival so the next read can be judged against it.
function carriedReadArrival(prevState: KeyParseState, isFlush: boolean, now: number, decoded: string) {
  return isFlush
    ? { lastReadAt: prevState.lastReadAt, lastReadSize: prevState.lastReadSize }
    : { lastReadAt: now, lastReadSize: decoded.length }
}

export function parseMultipleKeypresses(
  prevState: KeyParseState,
  input: Buffer | string | null = '',
  now: number = Date.now()
): [ParsedInput[], KeyParseState] {
  const isFlush = input === null
  const [decoded, utf8Tail] = decodeReadWithUtf8Tail(prevState, input)

  const [held, inputString] = resumeHeldReturn(prevState, decoded, isFlush, now)
  const keys: ParsedInput[] = [...held]
  const burst: TextBurst = createTextBurst(prevState, isFlush)

  // Get or create tokenizer
  const tokenizer = prevState._tokenizer ?? createTokenizer({ x10Mouse: true, legacyAltEnter: true })

  // Tokenize the input
  const tokens = isFlush ? tokenizer.flush() : tokenizer.feed(inputString)

  // Convert tokens to parsed keys, handling paste mode
  let inPaste = prevState.mode === 'IN_PASTE'
  let pasteBuffer = prevState.pasteBuffer

  for (const [index, token] of tokens.entries()) {
    if (token.type === 'sequence') {
      if (token.value === PASTE_START) {
        inPaste = true
        pasteBuffer = ''
      } else if (token.value === PASTE_END) {
        // Always emit a paste key, even for empty pastes. This allows
        // downstream handlers to detect empty pastes (e.g., for clipboard
        // image handling on macOS). The paste content may be empty string.
        keys.push(createPasteKey(pasteBuffer))
        inPaste = false
        pasteBuffer = ''
      } else if (inPaste) {
        // Sequences inside paste are treated as literal text
        pasteBuffer += token.value
      } else {
        const response = parseTerminalResponse(token.value)

        if (response) {
          keys.push({ kind: 'response', sequence: token.value, response })
        } else {
          const mouse = parseMouseEvent(token.value)

          if (mouse) {
            keys.push(mouse)
          } else {
            keys.push(parseKeypress(token.value))
          }
        }
      }
    } else if (token.type === 'text') {
      if (inPaste) {
        pasteBuffer += token.value
      } else if (/^\[M[\x60-\x7f][\x20-\uffff]{2}$/.test(token.value)) {
        // Orphaned X10 wheel tail (legacy 1000/1002 terminals, fullscreen
        // only). If the buffered ESC was flushed as a lone Escape and the X10
        // payload (`[M` + 3 bytes) arrived as the next text token, re-synthesize
        // with ESC so the scroll event still fires instead of leaking. SGR mouse
        // reports no longer reach this branch — the tokenizer keeps an
        // incomplete CSI buffered across a flush and reassembles it (see
        // termio/tokenize.ts), so the old fragment/burst recovery is gone.
        const resynthesized = '\x1b' + token.value
        keys.push(parseKeypress(resynthesized))
      } else {
        keys.push(...parseTextToken(token.value, burst, index === tokens.length - 1 && !tokenizer.buffer(), now))
      }
    }
  }

  // If a terminal drops the paste-end marker, the App watchdog flushes the
  // partial paste and returns to normal input instead of swallowing all future
  // keystrokes as paste content.
  if (isFlush && inPaste) {
    if (pasteBuffer) {
      keys.push(createPasteKey(pasteBuffer))
    }

    inPaste = false
    pasteBuffer = ''
  }

  // Build new state
  const newState: KeyParseState = {
    mode: inPaste ? 'IN_PASTE' : 'NORMAL',
    incomplete: tokenizer.buffer(),
    pasteBuffer,
    pendingReturn: burst.pendingReturn,
    // Only ever set on the branch that armed pendingReturn; undefined otherwise.
    pendingReturnHumanish: burst.pendingReturnHumanish,
    pasteBurstAt: extendPasteBurst(burst.pasteBurstAt, isFlush, now),
    ...carriedReadArrival(prevState, isFlush, now, decoded),
    _utf8Tail: utf8Tail,
    _tokenizer: tokenizer
  }

  return [keys, newState]
}

const keyName: Record<string, string> = {
  /* xterm/gnome ESC O letter */
  OP: 'f1',
  OQ: 'f2',
  OR: 'f3',
  OS: 'f4',
  /* Application keypad mode (numpad digits 0-9) */
  Op: '0',
  Oq: '1',
  Or: '2',
  Os: '3',
  Ot: '4',
  Ou: '5',
  Ov: '6',
  Ow: '7',
  Ox: '8',
  Oy: '9',
  /* Application keypad mode (numpad operators) */
  Oj: '*',
  Ok: '+',
  Ol: ',',
  Om: '-',
  On: '.',
  Oo: '/',
  OM: 'return',
  /* xterm/rxvt ESC [ number ~ */
  '[11~': 'f1',
  '[12~': 'f2',
  '[13~': 'f3',
  '[14~': 'f4',
  /* from Cygwin and used in libuv */
  '[[A': 'f1',
  '[[B': 'f2',
  '[[C': 'f3',
  '[[D': 'f4',
  '[[E': 'f5',
  /* common */
  '[15~': 'f5',
  '[17~': 'f6',
  '[18~': 'f7',
  '[19~': 'f8',
  '[20~': 'f9',
  '[21~': 'f10',
  '[23~': 'f11',
  '[24~': 'f12',
  /* xterm ESC [ letter */
  '[A': 'up',
  '[B': 'down',
  '[C': 'right',
  '[D': 'left',
  '[E': 'clear',
  '[F': 'end',
  '[H': 'home',
  /* xterm/gnome ESC O letter */
  OA: 'up',
  OB: 'down',
  OC: 'right',
  OD: 'left',
  OE: 'clear',
  OF: 'end',
  OH: 'home',
  /* xterm/rxvt ESC [ number ~ */
  '[1~': 'home',
  '[2~': 'insert',
  '[3~': 'delete',
  '[4~': 'end',
  '[5~': 'pageup',
  '[6~': 'pagedown',
  /* putty */
  '[[5~': 'pageup',
  '[[6~': 'pagedown',
  /* rxvt */
  '[7~': 'home',
  '[8~': 'end',
  /* rxvt keys with modifiers */
  '[a': 'up',
  '[b': 'down',
  '[c': 'right',
  '[d': 'left',
  '[e': 'clear',

  '[2$': 'insert',
  '[3$': 'delete',
  '[5$': 'pageup',
  '[6$': 'pagedown',
  '[7$': 'home',
  '[8$': 'end',

  Oa: 'up',
  Ob: 'down',
  Oc: 'right',
  Od: 'left',
  Oe: 'clear',

  '[2^': 'insert',
  '[3^': 'delete',
  '[5^': 'pageup',
  '[6^': 'pagedown',
  '[7^': 'home',
  '[8^': 'end',
  /* misc. */
  '[Z': 'tab'
}

export const nonAlphanumericKeys = [
  // Filter out single-character values (digits, operators from numpad) since
  // those are printable characters that should produce input
  ...Object.values(keyName).filter(v => v.length > 1),
  // escape and backspace are assigned directly in parseKeypress (not via the
  // keyName map), so the spread above misses them. Without these, ctrl+escape
  // via Kitty/modifyOtherKeys leaks the literal word "escape" as input text
  // (input-event.ts:58 assigns keypress.name when ctrl is set).
  'escape',
  'backspace',
  'wheelup',
  'wheeldown',
  'mouse'
]

const isShiftKey = (code: string): boolean => {
  return ['[a', '[b', '[c', '[d', '[e', '[2$', '[3$', '[5$', '[6$', '[7$', '[8$', '[Z'].includes(code)
}

const isCtrlKey = (code: string): boolean => {
  return ['Oa', 'Ob', 'Oc', 'Od', 'Oe', '[2^', '[3^', '[5^', '[6^', '[7^', '[8^'].includes(code)
}

/**
 * Decode XTerm-style modifier value to individual flags.
 * Modifier encoding: 1 + (shift ? 1 : 0) + (alt ? 2 : 0) + (ctrl ? 4 : 0) + (super ? 8 : 0)
 *
 * Note: `meta` here means Alt/Option (bit 2). `super` is a distinct
 * modifier (bit 8, i.e. Cmd on macOS / Win key). Most legacy terminal
 * sequences can't express super — it only arrives via kitty keyboard
 * protocol (CSI u) or xterm modifyOtherKeys.
 */
function decodeModifier(modifier: number): {
  shift: boolean
  meta: boolean
  ctrl: boolean
  super: boolean
} {
  const m = modifier - 1

  return {
    shift: !!(m & 1),
    meta: !!(m & 2),
    ctrl: !!(m & 4),
    super: !!(m & 8)
  }
}

/**
 * Map keycode to key name for modifyOtherKeys/CSI u sequences.
 * Handles both ASCII keycodes and Kitty keyboard protocol functional keys.
 *
 * Numpad codepoints are from Unicode Private Use Area, defined at:
 * https://sw.kovidgoyal.net/kitty/keyboard-protocol/#functional-key-definitions
 */
/**
 * The codepoint a CSI u key is named by. A Ctrl/Alt/Super chord whose active
 * layout produced a non-ASCII character (Ctrl+С on Russian) is named by its
 * base-layout key when the terminal reported one, so shortcuts keep working on
 * non-Latin layouts; every other key keeps the character it typed.
 */
function csiUChordCodepoint(match: RegExpExecArray, mods: { ctrl: boolean; meta: boolean; super: boolean }) {
  const codepoint = parseInt(match[1]!, 10)
  const base = match[3] ? parseInt(match[3], 10) : undefined

  return base !== undefined && codepoint > 127 && (mods.ctrl || mods.meta || mods.super) ? base : codepoint
}

function keycodeToName(keycode: number): string | undefined {
  switch (keycode) {
    // Kitty keyboard protocol functional keys (F13 through F24) are the
    // first function-key codepoints in the private-use range. F1 through F12
    // use their legacy CSI/SS3 sequences below.

    case 9:
      return 'tab'

    case 13:
      return 'return'

    case 27:
      return 'escape'

    case 32:
      return 'space'

    case 127:
      return 'backspace'

    // Kitty keyboard protocol numpad keys (KP_0 through KP_9)
    case 57399:
      return '0'

    case 57400:
      return '1'

    case 57401:
      return '2'

    case 57402:
      return '3'

    case 57403:
      return '4'

    case 57404:
      return '5'

    case 57405:
      return '6'

    case 57406:
      return '7'

    case 57407:
      return '8'

    case 57408:
      return '9'

    case 57409: // KP_DECIMAL
      return '.'

    case 57410: // KP_DIVIDE
      return '/'

    case 57411: // KP_MULTIPLY
      return '*'

    case 57412: // KP_SUBTRACT
      return '-'

    case 57413: // KP_ADD
      return '+'

    case 57414: // KP_ENTER
      return 'return'

    case 57415: // KP_EQUAL
      return '='

    default:
      // Printable ASCII characters
      if (keycode >= 32 && keycode <= 126) {
        return String.fromCharCode(keycode).toLowerCase()
      }

      return undefined
  }
}

export type ParsedKey = {
  kind: 'key'
  fn: boolean
  name: string | undefined
  ctrl: boolean
  meta: boolean
  shift: boolean
  option: boolean
  super: boolean
  sequence: string | undefined
  raw: string | undefined
  code?: string
  isPasted: boolean
}

/** A terminal response sequence (DECRPM, DA1, OSC reply, etc.) parsed
 *  out of the input stream. Not user input — consumers should dispatch
 *  to a response handler. */
export type ParsedResponse = {
  kind: 'response'
  /** Raw escape sequence bytes, for debugging/logging */
  sequence: string
  response: TerminalResponse
}

/** SGR mouse event with coordinates. Emitted for clicks, drags, and
 *  releases (wheel events remain ParsedKey). col/row are 1-indexed
 *  from the terminal sequence (CSI < btn;col;row M/m). */
export type ParsedMouse = {
  kind: 'mouse'
  /** Raw SGR button code. Low 2 bits = button (0=left,1=mid,2=right),
   *  bit 5 (0x20) = drag/motion, bit 6 (0x40) = wheel. */
  button: number
  /** 'press' for M terminator, 'release' for m terminator */
  action: 'press' | 'release'
  /** 1-indexed column (from terminal) */
  col: number
  /** 1-indexed row (from terminal) */
  row: number
  sequence: string
}

/** Everything that can come out of the input parser: a user keypress/paste,
 *  a mouse click/drag event, or a terminal response to a query we sent. */
export type ParsedInput = ParsedKey | ParsedMouse | ParsedResponse

/**
 * Parse an SGR mouse event sequence into a ParsedMouse, or null if not a
 * mouse event or if it's a wheel event (wheel stays as ParsedKey for the
 * keybinding system). Button bit 0x40 = wheel, bit 0x20 = drag/motion.
 */
function parseMouseEvent(s: string): ParsedMouse | null {
  const match = SGR_MOUSE_RE.exec(s)

  if (!match) {
    return null
  }

  const button = parseInt(match[1]!, 10)

  // Wheel events (bit 6 set, low bits 0/1 for up/down) stay as ParsedKey
  // so the keybinding system can route them to scroll handlers.
  if ((button & 0x40) !== 0) {
    return null
  }

  return {
    kind: 'mouse',
    button,
    action: match[4] === 'M' ? 'press' : 'release',
    col: parseInt(match[2]!, 10),
    row: parseInt(match[3]!, 10),
    sequence: s
  }
}

function parseKeypress(s: string = ''): ParsedKey {
  let parts

  const key: ParsedKey = {
    kind: 'key',
    name: '',
    fn: false,
    ctrl: false,
    meta: false,
    shift: false,
    option: false,
    super: false,
    sequence: s,
    raw: s,
    isPasted: false
  }

  key.sequence = key.sequence || s || key.name

  // Handle CSI u (kitty keyboard protocol): ESC [ codepoint [; modifier] u
  // Example: ESC[13;2u = Shift+Enter, ESC[27u = Escape (no modifiers)
  let match: RegExpExecArray | null

  if ((match = CSI_U_RE.exec(s))) {
    // Modifier defaults to 1 (no modifiers) when not present
    const modifier = match[4] ? parseInt(match[4], 10) : 1
    const mods = decodeModifier(modifier)
    const name = keycodeToName(csiUChordCodepoint(match, mods))

    return {
      kind: 'key',
      name,
      fn: Boolean(name?.startsWith('f')),
      ctrl: mods.ctrl,
      meta: mods.meta,
      shift: mods.shift,
      option: false,
      super: mods.super,
      sequence: s,
      raw: s,
      isPasted: false
    }
  }

  // Handle xterm modifyOtherKeys: ESC [ 27 ; modifier ; keycode ~
  // Must run before FN_KEY_RE — FN_KEY_RE only allows 2 params before ~ and
  // would leave the tail as garbage if it partially matched.
  if ((match = MODIFY_OTHER_KEYS_RE.exec(s))) {
    const mods = decodeModifier(parseInt(match[1]!, 10))
    const name = keycodeToName(parseInt(match[2]!, 10))

    return {
      kind: 'key',
      name,
      fn: false,
      ctrl: mods.ctrl,
      meta: mods.meta,
      shift: mods.shift,
      option: false,
      super: mods.super,
      sequence: s,
      raw: s,
      isPasted: false
    }
  }

  // SGR mouse wheel events. Click/drag/release events are handled
  // earlier by parseMouseEvent and emitted as ParsedMouse, so they
  // never reach here. Mask with 0x43 (bits 6+1+0) to check wheel-flag
  // + direction while ignoring modifier bits (Shift=0x04, Meta=0x08,
  // Ctrl=0x10) — modified wheel events (e.g. Ctrl+scroll, button=80)
  // should still be recognized as wheelup/wheeldown. Preserve those
  // modifier bits for callers that bind modified wheel gestures.
  if ((match = SGR_MOUSE_RE.exec(s))) {
    const button = parseInt(match[1]!, 10)

    if ((button & 0x43) === 0x40) {
      return createWheelKey(s, 'wheelup', button)
    }

    if ((button & 0x43) === 0x41) {
      return createWheelKey(s, 'wheeldown', button)
    }

    // Shouldn't reach here (parseMouseEvent catches non-wheel) but be safe
    return createNavKey(s, 'mouse', false)
  }

  // X10 mouse: CSI M + 3 raw bytes (Cb+32, Cx+32, Cy+32). Terminals that
  // ignore DECSET 1006 (SGR) but honor 1000/1002 emit this legacy encoding.
  // Button bits match SGR: 0x40 = wheel, low bit = direction. Non-wheel
  // X10 events (clicks/drags) are swallowed here — we only enable mouse
  // tracking in alt-screen and only need wheel for ScrollBox.
  if (s.length === 6 && s.startsWith('\x1b[M')) {
    const button = s.charCodeAt(3) - 32

    if ((button & 0x43) === 0x40) {
      return createWheelKey(s, 'wheelup', button)
    }

    if ((button & 0x43) === 0x41) {
      return createWheelKey(s, 'wheeldown', button)
    }

    return createNavKey(s, 'mouse', false)
  }

  if (s === '\r' || s === '\n' || s === '\x1b\r' || s === '\x1b\n') {
    key.raw = undefined
    key.name = 'return'
    key.meta = s.startsWith('\x1b')
  } else if (s === '\t') {
    key.name = 'tab'
  } else if (s === '\b' || s === '\x1b\b') {
    key.name = 'backspace'
    key.meta = s.charAt(0) === '\x1b'
  } else if (s === '\x7f' || s === '\x1b\x7f') {
    key.name = 'backspace'
    key.meta = s.charAt(0) === '\x1b'
  } else if (s === '\x1b' || s === '\x1b\x1b') {
    key.name = 'escape'
    key.meta = s.length === 2
  } else if (s === ' ' || s === '\x1b ') {
    key.name = 'space'
    key.meta = s.length === 2
  } else if (s === '\x1f') {
    key.name = '_'
    key.ctrl = true
  } else if (s <= '\x1a' && s.length === 1) {
    key.name = String.fromCharCode(s.charCodeAt(0) + 'a'.charCodeAt(0) - 1)
    key.ctrl = true
  } else if (s.length === 1 && s >= '0' && s <= '9') {
    key.name = 'number'
  } else if (s.length === 1 && s >= 'a' && s <= 'z') {
    key.name = s
  } else if (s.length === 1 && s >= 'A' && s <= 'Z') {
    key.name = s.toLowerCase()
    key.shift = true
  } else if ((parts = META_KEY_CODE_RE.exec(s))) {
    key.meta = true
    key.shift = /^[A-Z]$/.test(parts[1]!)
  } else if ((parts = FN_KEY_RE.exec(s))) {
    const segs = [...s]

    if (segs[0] === '\u001b' && segs[1] === '\u001b') {
      key.option = true
    }

    const code = [parts[1], parts[2], parts[4], parts[6]].filter(Boolean).join('')

    const modifier = ((parts[3] || parts[5] || 1) as number) - 1

    key.ctrl = !!(modifier & 4)
    key.meta = !!(modifier & 2)
    key.super = !!(modifier & 8)
    key.shift = !!(modifier & 1)
    key.code = code

    key.name = keyName[code]
    key.fn = Boolean(key.name?.startsWith('f'))
    key.shift = isShiftKey(code) || key.shift
    key.ctrl = isCtrlKey(code) || key.ctrl
  }

  // iTerm in natural text editing mode
  if (key.raw === '\x1Bb') {
    key.meta = true
    key.name = 'left'
  } else if (key.raw === '\x1Bf') {
    key.meta = true
    key.name = 'right'
  }

  switch (s) {
    case '\u001b[1~':
      return createNavKey(s, 'home', false)

    case '\u001b[4~':
      return createNavKey(s, 'end', false)

    case '\u001b[5~':
      return createNavKey(s, 'pageup', false)

    case '\u001b[6~':
      return createNavKey(s, 'pagedown', false)

    case '\u001b[1;5D':
      return createNavKey(s, 'left', true)

    case '\u001b[1;5C':
      return createNavKey(s, 'right', true)
  }

  return key
}

function createNavKey(s: string, name: string, ctrl: boolean): ParsedKey {
  return {
    kind: 'key',
    name,
    ctrl,
    meta: false,
    shift: false,
    option: false,
    super: false,
    fn: false,
    sequence: s,
    raw: s,
    isPasted: false
  }
}

function createWheelKey(s: string, name: 'wheelup' | 'wheeldown', button: number): ParsedKey {
  return {
    kind: 'key',
    name,
    ctrl: !!(button & 0x10),
    meta: !!(button & 0x08),
    shift: !!(button & 0x04),
    option: false,
    super: false,
    fn: false,
    sequence: s,
    raw: s,
    isPasted: false
  }
}
