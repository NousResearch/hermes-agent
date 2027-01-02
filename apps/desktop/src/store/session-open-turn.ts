/** Which chat open is the latest. Every open takes a turn before it connects to its agent, which can
 *  last seconds; one whose turn has passed gives up instead of covering what the user chose since. */
export let openSessionGeneration = 0

/** Take the next turn: every open still on its way is superseded. */
export function supersedeSessionOpens(): number {
  return ++openSessionGeneration
}
