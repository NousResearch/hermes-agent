import { useEffect, useRef, type RefObject } from "react";
import { useI18n } from "@/i18n";

/**
 * Mobile input overlay for the dashboard chat terminal.
 *
 * On touch devices, xterm.js's hidden helper textarea does not accept
 * reliable input from Gboard and other IME-first mobile keyboards:
 * `insertCompositionText` traps every character in the composition
 * buffer until an explicit commit (so nothing echoes), and Enter is
 * delivered as `insertLineBreak` with no `keydown` (so submit never
 * fires). This overlay renders a real `<input>` in front of the
 * terminal and forwards its value through the same `forwardPtyData`
 * path desktop keystrokes use, so the embedded Ink TUI sees the
 * identical byte stream a desktop keyboard would produce.
 *
 * The parent (ChatPage) gates the mount on a mobile-shape check and
 * neutralises the xterm helper textarea when the overlay is up, so
 * the two input paths never fight for focus. Desktop never mounts
 * this component.
 */

const DEL = "\x7f";

/**
 * Compute the PTY delta between the previously-seen value and the
 * current input value. Operates on UTF-16 code units (JavaScript
 * String.length) so a backspace on an emoji sends exactly one `\x7f`
 * per surrogate half the TUI buffer holds, matching the Ink
 * prompt's `slice(0, -1)` semantics. Surrogate pairs are kept
 * atomic when choosing where to split the common prefix / suffix.
 */
export function diff(prev: string, next: string): string {
  if (next === prev) return "";
  if (next.startsWith(prev)) return next.slice(prev.length);
  if (prev.startsWith(next)) return DEL.repeat(prev.length - next.length);

  let head = 0;
  const maxHead = Math.min(prev.length, next.length);
  while (head < maxHead && prev.charCodeAt(head) === next.charCodeAt(head)) {
    head += 1;
  }
  let tail = 0;
  const maxTail = Math.min(prev.length - head, next.length - head);
  while (
    tail < maxTail &&
    prev.charCodeAt(prev.length - 1 - tail) ===
      next.charCodeAt(next.length - 1 - tail)
  ) {
    tail += 1;
  }
  // Never split a surrogate pair — step `head`/`tail` back one if we
  // landed between a high and a low surrogate.
  if (head > 0 && head < prev.length) {
    const c = prev.charCodeAt(head);
    if (c >= 0xdc00 && c <= 0xdfff) head -= 1;
  }
  if (tail > 0) {
    const c = prev.charCodeAt(prev.length - tail);
    if (c >= 0xdc00 && c <= 0xdfff) tail -= 1;
  }

  const removed = prev.length - head - tail;
  const inserted = next.slice(head, next.length - tail);
  return DEL.repeat(removed) + inserted;
}

export interface MobilePtyOverlayProps {
  /**
   * Mutable ref whose current value sends a byte stream to the PTY.
   * Null while the parent effect that owns the WebSocket is not
   * attached (handles React StrictMode double-mount).
   */
  sendRef: RefObject<((data: string) => void) | null>;
  /** The xterm host `<div>` — the same ref passed to `term.open()`. */
  hostRef: RefObject<HTMLDivElement | null>;
  background: string;
  foreground: string;
  cursor: string;
  fontFamily: string;
  fontSize: number;
}

export function MobilePtyOverlay({
  sendRef,
  hostRef,
  background,
  foreground,
  cursor,
  fontFamily,
  fontSize,
}: MobilePtyOverlayProps) {
  const { t } = useI18n();
  const containerRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const labelRef = useRef<HTMLSpanElement | null>(null);
  const lastValueRef = useRef("");
  const composingRef = useRef(false);
  const submittingRef = useRef(false);

  useEffect(() => {
    const el = inputRef.current;
    if (!el) return;

    const send = (data: string) => {
      const fn = sendRef.current;
      if (fn) fn(data);
    };

    const flushInput = () => {
      if (composingRef.current) return;
      if (submittingRef.current) return;
      const prev = lastValueRef.current;
      const next = el.value;
      const delta = diff(prev, next);
      if (delta) send(delta);
      lastValueRef.current = next;
    };

    const submit = () => {
      if (submittingRef.current) return;
      submittingRef.current = true;
      // `input` events fired AFTER our value reset are swallowed by
      // the flushInput guard above; a setTimeout(0) clears the ref
      // on the next macrotask (microtask drains between keydown and
      // the paired beforeinput in Chromium, which would let the
      // second path fire twice). Focus events clear it too, so a
      // background-tab-throttled timer never freezes the input.
      setTimeout(() => {
        submittingRef.current = false;
      }, 0);
      const tail = diff(lastValueRef.current, el.value);
      send(tail + "\r");
      el.value = "";
      lastValueRef.current = "";
    };

    const handleInput = () => flushInput();

    const handleKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === "Enter" && !ev.shiftKey && !ev.isComposing) {
        ev.preventDefault();
        submit();
      }
    };

    const handleBeforeInput = (ev: InputEvent) => {
      // Two Gboard-era submit paths: `insertLineBreak` (typed Enter
      // with no keydown) and `insertText` carrying a literal "\n"
      // (swipe-to-send on some SwiftKey / Samsung builds).
      if (ev.inputType === "insertLineBreak") {
        ev.preventDefault();
        submit();
        return;
      }
      if (ev.inputType === "insertText" && ev.data === "\n") {
        ev.preventDefault();
        submit();
      }
    };

    const handleCompositionStart = () => {
      composingRef.current = true;
    };

    const handleCompositionEnd = () => {
      composingRef.current = false;
      flushInput();
    };

    const handleFocus = () => {
      submittingRef.current = false;
    };

    el.addEventListener("input", handleInput);
    el.addEventListener("keydown", handleKeyDown);
    el.addEventListener("beforeinput", handleBeforeInput);
    el.addEventListener("compositionstart", handleCompositionStart);
    el.addEventListener("compositionend", handleCompositionEnd);
    el.addEventListener("focus", handleFocus);

    return () => {
      el.removeEventListener("input", handleInput);
      el.removeEventListener("keydown", handleKeyDown);
      el.removeEventListener("beforeinput", handleBeforeInput);
      el.removeEventListener("compositionstart", handleCompositionStart);
      el.removeEventListener("compositionend", handleCompositionEnd);
      el.removeEventListener("focus", handleFocus);
    };
  }, [sendRef]);

  // Keyboard-aware layout. A fixed-position wrapper tracks the
  // visualViewport bottom so it rides above the soft keyboard; the
  // xterm host gets a matching padding-bottom so the submitted
  // prompt line stays visible instead of hiding behind the overlay.
  useEffect(() => {
    if (typeof window === "undefined") return;
    const vv = window.visualViewport;
    const wrapper = containerRef.current;
    if (!wrapper) return;

    const apply = () => {
      const kb = vv
        ? Math.max(0, window.innerHeight - vv.height - vv.offsetTop)
        : 0;
      wrapper.style.bottom = `${kb}px`;
      const host = hostRef.current;
      if (host) host.style.paddingBottom = `${wrapper.offsetHeight + kb}px`;
    };

    apply();
    vv?.addEventListener("resize", apply);
    vv?.addEventListener("scroll", apply);
    const ro = new ResizeObserver(apply);
    ro.observe(wrapper);

    return () => {
      vv?.removeEventListener("resize", apply);
      vv?.removeEventListener("scroll", apply);
      ro.disconnect();
      const host = hostRef.current;
      if (host) host.style.paddingBottom = "";
    };
  }, [hostRef]);

  // Tap the transcript to focus the overlay. `click` (not
  // `touchstart`) fires only on a tap without movement, so scrolling
  // the transcript doesn't resurface the keyboard mid-gesture on iOS.
  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    const handleClick = (ev: MouseEvent) => {
      const target = ev.target as HTMLElement | null;
      if (!target) return;
      if (target.closest("a, button, input, textarea, select, [role='button']")) {
        return;
      }
      const input = inputRef.current;
      if (!input || document.activeElement === input) return;
      input.focus();
    };
    host.addEventListener("click", handleClick);
    return () => {
      host.removeEventListener("click", handleClick);
    };
  }, [hostRef]);

  const labelId = "hermes-mobile-pty-overlay-label";

  return (
    <div
      ref={containerRef}
      data-testid="hermes-mobile-pty-overlay"
      className="fixed inset-x-0 bottom-0 z-30 touch-manipulation border-t pb-[env(safe-area-inset-bottom)]"
      style={{
        background,
        borderTopColor: `${foreground}33`,
      }}
    >
      <span id={labelId} ref={labelRef} className="sr-only">
        {t.chatPage.mobileOverlay.ariaLabel}
      </span>
      <input
        ref={inputRef}
        type="text"
        inputMode="text"
        autoComplete="off"
        autoCorrect="off"
        autoCapitalize="off"
        spellCheck={false}
        enterKeyHint="send"
        placeholder={t.chatPage.mobileOverlay.placeholder}
        aria-labelledby={labelId}
        className="m-0 w-full border-0 px-3 py-2 leading-tight outline-none"
        style={{
          background,
          color: foreground,
          caretColor: cursor,
          fontFamily,
          fontSize: `${fontSize}px`,
        }}
      />
    </div>
  );
}

export default MobilePtyOverlay;
