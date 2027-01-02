import { useId } from 'react'

/** The id one row carries, so the field that keeps the focus can name it. */
export const activeOptionId = (listId: string, key: string): string => `${listId}-${encodeURIComponent(key)}`

/** A text field that keeps the focus while the arrow keys move a highlight through a list beside it. A screen
 *  reader learns which row is highlighted only from these attributes. `activeKey` is the highlighted row's key,
 *  absent while no row is. */
export function useActiveOption(open: boolean, activeKey: string | undefined) {
  const listId = useId()

  return {
    fieldProps: {
      'aria-activedescendant': open && activeKey !== undefined ? activeOptionId(listId, activeKey) : undefined,
      'aria-autocomplete': 'list',
      'aria-controls': open ? listId : undefined
    } as const,
    listId
  }
}
