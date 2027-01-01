/** Toasts are portaled above modals, so a press on one reads as "outside" the dialog under it.
 *  Vetoing that keeps a toast's × from dismissing the dialog or sheet as well. The toast's own action
 *  (`data-toast-action`) still closes it: it can lead to a page or chat the dialog would cover. */
export function keepOpenForToast<E extends Event>(handler?: (event: E) => void): (event: E) => void {
  return event => {
    const target = (event as Event & { detail?: { originalEvent?: Event } }).detail?.originalEvent?.target

    if (
      target instanceof Element &&
      target.closest('[data-toast-region]') &&
      !target.closest('[data-toast-action]')
    ) {
      event.preventDefault()

      return
    }

    handler?.(event)
  }
}
