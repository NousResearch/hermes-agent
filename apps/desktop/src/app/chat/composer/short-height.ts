/** Whether a short viewport collapses THIS composer's control row to its Send button.
 *  A short viewport folds a closed control row away on touch and fine pointers alike, keeping the row
 *  mounted only while THIS composer's own model menu is open so a raised keyboard cannot unmount an open
 *  menu mid-pick. Answers for one composer — never for the pane next door. */
export function shortHeightCollapse(shortViewport: boolean, modelMenuOpen: boolean): boolean {
  return shortViewport && !modelMenuOpen
}
