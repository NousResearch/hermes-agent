/** Toasts are portaled above modals, so a press on one reads as "outside" the dialog under it.
 *  Vetoing that keeps a toast's × from dismissing the dialog or sheet as well. */
export function keepOpenForToast<E extends Event>(handler?: (event: E) => void): (event: E) => void {
  return event => {
    const target = (event as Event & { detail?: { originalEvent?: Event } }).detail?.originalEvent?.target

    if (target instanceof Element && target.closest('[data-toast-region]')) {
      event.preventDefault()

      return
    }

    handler?.(event)
  }
}
