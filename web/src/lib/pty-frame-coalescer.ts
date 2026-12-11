/**
 * Coalesces PTY output frames before they reach xterm.
 *
 * The PTY bridge forwards one WebSocket frame per 64KiB read with no
 * batching, and the chat page used to run decode + shaping scan +
 * `term.write` synchronously for every frame — including while the chat
 * tab was hidden behind another dashboard route (ChatPage stays mounted,
 * just `display: none`). Sustained Ink output (streaming, spinners, tool
 * dumps, resume replay) could saturate the renderer main thread while
 * memory stayed flat, freezing every page in the tab.
 *
 * This buffer sits between the per-frame decode/sanitize step and
 * `term.write`: pushes are joined and written once per animation frame,
 * and while the chat tab is inactive nothing is written or scheduled —
 * output accumulates (bounded to the newest `maxBufferedChars`, mirroring
 * the server PTY ring) and flushes when the tab becomes active again.
 */
export interface PtyFrameCoalescerOptions {
  write: (text: string) => void;
  isActive: () => boolean;
  schedule?: (callback: () => void) => number;
  cancel?: (handle: number) => void;
  maxBufferedChars?: number;
}

const DEFAULT_MAX_BUFFERED_CHARS = 1024 * 1024;

export interface PtyFlushSinkDeps {
  write: (text: string, followScroll: (() => void) | undefined) => void;
  scrollToBottom: () => void;
  shouldFollowScroll: () => boolean;
  onWritten?: (text: string) => void;
  getWebglAddon: () => { dispose(): void } | null;
  clearWebglAddon: () => void;
  needsDomShaping: (text: string) => boolean;
}

/**
 * The write end of the coalescer: on each flush, drop the WebGL addon if
 * the payload needs DOM shaping, write once with the scroll pin as the
 * xterm write callback, then report the written payload (resume
 * hydration keys off what actually landed in the terminal).
 */
export function createPtyFlushSink(
  deps: PtyFlushSinkDeps,
): (text: string) => void {
  return (text) => {
    const webglAddon = deps.getWebglAddon();
    if (webglAddon && deps.needsDomShaping(text)) {
      try {
        webglAddon.dispose();
      } catch {
        /* already gone */
      }
      deps.clearWebglAddon();
    }
    const followScroll = deps.shouldFollowScroll()
      ? deps.scrollToBottom
      : undefined;
    deps.write(text, followScroll);
    deps.onWritten?.(text);
  };
}

export interface ChatPtyCoalescerDeps extends PtyFlushSinkDeps {
  isActive: () => boolean;
  ref: { current: PtyFrameCoalescer | null };
  schedule?: (callback: () => void) => number;
  cancel?: (handle: number) => void;
  maxBufferedChars?: number;
}

/**
 * Builds the coalescer wired to its flush sink and registers it in the
 * caller's ref (the PTY effect owns the instance; the tab-return effect
 * reaches it through the ref to flush output buffered while hidden).
 */
export function createChatPtyCoalescer(
  deps: ChatPtyCoalescerDeps,
): PtyFrameCoalescer {
  const coalescer = new PtyFrameCoalescer({
    write: createPtyFlushSink(deps),
    isActive: deps.isActive,
    schedule: deps.schedule,
    cancel: deps.cancel,
    maxBufferedChars: deps.maxBufferedChars,
  });
  deps.ref.current = coalescer;
  return coalescer;
}

export class PtyFrameCoalescer {
  readonly #write: (text: string) => void;
  readonly #isActive: () => boolean;
  readonly #schedule: (callback: () => void) => number;
  readonly #cancel: (handle: number) => void;
  readonly #maxBufferedChars: number;

  #parts: string[] = [];
  #head = 0;
  #bufferedChars = 0;
  #scheduledHandle: number | null = null;
  #disposed = false;

  constructor(options: PtyFrameCoalescerOptions) {
    this.#write = options.write;
    this.#isActive = options.isActive;
    this.#schedule =
      options.schedule ?? ((cb) => requestAnimationFrame(cb));
    this.#cancel =
      options.cancel ??
      ((handle) => {
        cancelAnimationFrame(handle);
      });
    this.#maxBufferedChars =
      options.maxBufferedChars ?? DEFAULT_MAX_BUFFERED_CHARS;
  }

  get bufferedChars(): number {
    return this.#bufferedChars;
  }

  push(text: string): void {
    if (this.#disposed || text === "") return;
    this.#parts.push(text);
    this.#bufferedChars += text.length;
    this.#trimToCap();
    if (this.#isActive()) this.#ensureScheduled();
  }

  requestFlush(): void {
    if (this.#disposed || this.#bufferedChars === 0) return;
    if (!this.#isActive()) return;
    this.#ensureScheduled();
  }

  flushNow(): void {
    this.#cancelScheduled();
    this.#writeNow();
  }

  dispose(): void {
    this.#disposed = true;
    this.#cancelScheduled();
    this.#parts = [];
    this.#head = 0;
    this.#bufferedChars = 0;
  }

  #ensureScheduled(): void {
    if (this.#scheduledHandle !== null || this.#disposed) return;
    this.#scheduledHandle = this.#schedule(() => {
      this.#scheduledHandle = null;
      if (this.#disposed || !this.#isActive()) return;
      this.#writeNow();
    });
  }

  #cancelScheduled(): void {
    if (this.#scheduledHandle === null) return;
    this.#cancel(this.#scheduledHandle);
    this.#scheduledHandle = null;
  }

  #writeNow(): void {
    if (this.#bufferedChars === 0) return;
    const text = this.#parts.slice(this.#head).join("");
    this.#parts = [];
    this.#head = 0;
    this.#bufferedChars = 0;
    this.#write(text);
  }

  #trimToCap(): void {
    while (this.#bufferedChars > this.#maxBufferedChars && this.#parts.length - this.#head > 1) {
      const dropped = this.#parts[this.#head] ?? "";
      this.#bufferedChars -= dropped.length;
      this.#head += 1;
    }
    if (this.#bufferedChars > this.#maxBufferedChars) {
      const only = this.#parts[this.#head] ?? "";
      const tail = only.slice(-this.#maxBufferedChars);
      this.#parts = [tail];
      this.#head = 0;
      this.#bufferedChars = tail.length;
      return;
    }
    // Reclaim the spent head prefix so a long inactive stretch does not
    // retain every dropped chunk in the backing array.
    if (this.#head > 0 && (this.#head === this.#parts.length || this.#head >= 1024)) {
      this.#parts = this.#parts.slice(this.#head);
      this.#head = 0;
    }
  }
}
