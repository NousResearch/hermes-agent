import { useAuiState } from "@assistant-ui/react";
import { useCallback, useEffect, useRef, useState } from "react";

const TYPED_CHAR = /[^\r\n]/;

/**
 * IME composition state for the composer: `composingRef` for the synchronous
 * guards (Enter, input skipping) and a reactive `composing` for the Portal
 * placeholder, which is a React overlay that only a state update can take down.
 *
 * A committing `compositionend` leaves text in the editor, but the composer
 * store only sees the flushed text a render or two later. Dropping `composing`
 * at once opened that gap, and the cycling headline re-mounted over the
 * committed characters for a frame (#168319). So a commit that leaves a typed
 * character keeps `composing` up until the store holds one too; an empty
 * commit (a cancelled preedit) releases it at once.
 */
export function useComposerComposing() {
  const composingRef = useRef(false);
  const [preedit, setPreedit] = useState(false);
  const [commitHold, setCommitHold] = useState(false);
  const storeHasTypedChar = useAuiState((s) =>
    TYPED_CHAR.test(s.composer.text),
  );

  useEffect(() => {
    if (commitHold && storeHasTypedChar) {
      setCommitHold(false);
    }
  }, [commitHold, storeHasTypedChar]);

  const setComposing = useCallback((next: boolean) => {
    composingRef.current = next;
    setPreedit(next);
    setCommitHold(false);
  }, []);

  const clearComposing = useCallback(() => setComposing(false), [setComposing]);

  const endComposition = useCallback((editor: HTMLElement) => {
    composingRef.current = false;
    setPreedit(false);
    setCommitHold(TYPED_CHAR.test(editor.textContent ?? ""));
  }, []);

  return {
    clearComposing,
    composing: preedit || commitHold,
    composingRef,
    endComposition,
    setComposing,
  };
}
