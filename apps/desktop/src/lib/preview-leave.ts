/**
 * What an agent is told when a page with unsaved changes stayed where it was: the
 * page only refuses, so without this a click or a reload would look ignored.
 */

const held = new Set<string>()

export const PAGE_STAYED =
  'The page has unsaved changes and asked to stay, so it is still open and nothing in it was lost. Leaving it is up to the user.'

export function noteHeldByPage(tabId: string): void {
  held.add(tabId)
}

/** Whether `tabId`'s page refused to go since this was last asked; asking clears it. An action asks once
 *  before it starts, so that it reports only a refusal of its own. */
export const takeHeldByPage = (tabId: string): boolean => held.delete(tabId)
