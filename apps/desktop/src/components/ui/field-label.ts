import { createContext, useContext } from 'react'

/** The id of the visible text that labels a settings row, for the field drawn beside it. */
const FieldLabelContext = createContext<string | undefined>(undefined)

/** Around a row's control. Popovers and dialogs reset it (`value={undefined}`): their own fields are not the row's. */
export const FieldLabelProvider = FieldLabelContext.Provider

interface NamedField {
  'aria-label'?: string
  'aria-labelledby'?: string
  id?: string
}

/** The row label for a field that brings no name of its own. A field with an `id` may be tied to a `<label for>`,
 *  which `aria-labelledby` would override. */
export function useFieldLabel({ 'aria-label': label, 'aria-labelledby': labelledBy, id }: NamedField = {}) {
  const row = useContext(FieldLabelContext)

  return labelledBy ?? (label || id ? undefined : row)
}
