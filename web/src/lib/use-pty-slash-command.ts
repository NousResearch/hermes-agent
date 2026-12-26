import { useCallback, type RefObject } from "react";

import { shouldBlockPtyInput, type PtyConnectionState } from "@/lib/pty-reconnect";

// Drive a slash command into the live PTY chat with the same
// burst-then-Return timing as the image-attach path: the TUI executes
// it against its own session, so a sidebar pick (e.g. reasoning
// effort) reaches the running chat instead of only landing in config
// for the next /new. Returns false when the chat cannot accept input
// yet, so the caller can fall back to a "next /new" notice.
export function usePtySlashCommand(
  wsRef: RefObject<WebSocket | null>,
  ptyStateRef: RefObject<PtyConnectionState>,
): (command: string) => boolean {
  return useCallback((command: string): boolean => {
    const ws = wsRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN || shouldBlockPtyInput(ptyStateRef.current)) {
      return false;
    }
    ws.send(command);
    window.setTimeout(() => {
      const socket = wsRef.current;
      if (socket && socket.readyState === WebSocket.OPEN) {
        socket.send("\r");
      }
    }, 100);
    return true;
  }, [wsRef, ptyStateRef]);
}