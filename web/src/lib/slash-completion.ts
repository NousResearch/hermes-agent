import type { CompletionItem } from "@/components/SlashPopover";

/**
 * Reconstructs the composer's next input value after applying a slash
 * completion item.
 *
 * The server's "extras" completions (/compact, /details, /logs, etc.) return
 * their text WITH a leading "/" while plain commands return bare names
 * ("exit", "help"). `replaceFrom` is always 1 for slash completions (the
 * gateway's replace_from field), so naively concatenating
 * `input.slice(0, replaceFrom) + item.text` would double up the slash for
 * extras ("/" + "/compact" = "//compact"). Strip the item's own leading "/"
 * in that case. Mirrors the logic the TUI's Tab handler applies in
 * useInputHandlers.ts.
 */
export function resolveSlashCompletion(
  input: string,
  item: CompletionItem,
  replaceFrom: number,
): string {
  const text =
    input.startsWith("/") && item.text.startsWith("/") && replaceFrom > 0
      ? item.text.slice(1)
      : item.text;
  return input.slice(0, replaceFrom) + text;
}
