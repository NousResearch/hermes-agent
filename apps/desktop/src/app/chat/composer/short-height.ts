/** Whether a short viewport collapses THIS composer's control row to its Send button.
 *  A short viewport folds a closed control row away on touch and fine pointers alike, keeping the row
 *  mounted only while THIS composer's own model menu is open so a raised keyboard cannot unmount an open
 *  menu mid-pick. Answers for one composer — never for the pane next door. */
export function shortHeightCollapse(shortViewport: boolean, modelMenuOpen: boolean): boolean {
  return shortViewport && !modelMenuOpen
}

/** Whether the control row is the minimal one: requested by the surface, forced on first-run, or folded
 *  by a short viewport. One answer for the ChatBar, so the fold rule lives beside its two inputs. */
export function controlsFold(
  minimal: boolean,
  onboardingSolo: boolean,
  shortViewport: boolean,
  modelMenuOpen: boolean
): boolean {
  return minimal || onboardingSolo || shortHeightCollapse(shortViewport, modelMenuOpen)
}

/** Whether a compact model pill renders as a bare chevron instead of the active model name.
 *  Compact non-touch pills are icon-sized; a touch pill keeps the name readable, except when a short
 *  viewport has kept an already-open pill mounted and the row needs every pixel it can get. */
export function pillIsIconOnly(compact: boolean, touchPointer: boolean, shortViewport: boolean): boolean {
  return compact && (!touchPointer || shortViewport)
}
