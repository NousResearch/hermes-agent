import type {
  BrowserWindow,
  OpenDialogOptions,
  OpenDialogReturnValue,
  SaveDialogOptions,
  SaveDialogReturnValue
} from 'electron'

type DialogWindowLike = {
  isDestroyed: () => boolean
}

type DialogLike<TWindow extends DialogWindowLike = BrowserWindow> = {
  showOpenDialog: ((window: TWindow, options: OpenDialogOptions) => Promise<OpenDialogReturnValue>) &
    ((options: OpenDialogOptions) => Promise<OpenDialogReturnValue>)
  showSaveDialog: ((window: TWindow, options: SaveDialogOptions) => Promise<SaveDialogReturnValue>) &
    ((options: SaveDialogOptions) => Promise<SaveDialogReturnValue>)
}

/** Prefer a live invoking window over the primary window so sheets attach to the caller's window. */
export function resolveDialogParentWindow<TWindow extends DialogWindowLike>(
  parentWindow: TWindow | null | undefined,
  fallbackWindow: TWindow | null | undefined
): TWindow | null {
  if (parentWindow && !parentWindow.isDestroyed()) {
    return parentWindow
  }

  return fallbackWindow && !fallbackWindow.isDestroyed() ? fallbackWindow : null
}

/** Resolve the BrowserWindow that sent an IPC event, or null when unavailable. */
export function windowFromIpcEvent<TWindow>(
  event: unknown,
  fromWebContents: (sender: any) => TWindow | null | undefined
): TWindow | null {
  const sender = (event as { sender?: unknown } | null | undefined)?.sender

  return sender ? (fromWebContents(sender) ?? null) : null
}

export function showOpenDialogForWindow<TWindow extends DialogWindowLike>(
  dialog: Pick<DialogLike<TWindow>, 'showOpenDialog'>,
  options: OpenDialogOptions,
  parentWindow: TWindow | null | undefined,
  fallbackWindow: TWindow | null | undefined
): Promise<OpenDialogReturnValue> {
  const target = resolveDialogParentWindow(parentWindow, fallbackWindow)

  return target ? dialog.showOpenDialog(target, options) : dialog.showOpenDialog(options)
}

export function showSaveDialogForWindow<TWindow extends DialogWindowLike>(
  dialog: Pick<DialogLike<TWindow>, 'showSaveDialog'>,
  options: SaveDialogOptions,
  parentWindow: TWindow | null | undefined,
  fallbackWindow: TWindow | null | undefined
): Promise<SaveDialogReturnValue> {
  const target = resolveDialogParentWindow(parentWindow, fallbackWindow)

  return target ? dialog.showSaveDialog(target, options) : dialog.showSaveDialog(options)
}
