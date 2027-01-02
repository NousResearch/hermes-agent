/** Whether a compact model pill renders as a bare chevron instead of the active model name.
 *  Compact non-touch pills are icon-sized; a touch pill keeps the name readable, except when a short
 *  viewport needs every pixel it can get. */
export function pillIsIconOnly(compact: boolean, touchPointer: boolean, shortViewport: boolean): boolean {
  return compact && (!touchPointer || shortViewport)
}
