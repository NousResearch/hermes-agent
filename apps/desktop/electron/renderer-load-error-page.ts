/**
 * Visible renderer-load error page.
 *
 * The white-screen failure modes this exists for:
 *
 * 1. TORN BUNDLE after an update (#95575): `hermes update` replaces the app
 *    while its files are locked (antivirus, a still-running instance, an
 *    interrupted Windows replace), leaving index.html and its hashed chunks
 *    from DIFFERENT generations. The window loads, then dies on the first
 *    lazy import ("Failed to fetch dynamically imported module") — a white
 *    screen that no amount of restarting fixes.
 * 2. LOAD FAILURE: a missing/blocked index.html surfaces only as a bare
 *    ERR_FILE_NOT_FOUND window (see #39484) with a log line nobody sees.
 *
 * Both used to leave the user staring at a blank window with the only
 * explanation in `logs/desktop.log`. This module renders the failure INTO
 * the window — error code, what is missing, how to repair — with a Reload
 * button, so the white screen becomes a diagnosable, actionable surface.
 *
 * Pure + injectable so it is testable without booting Electron: the page is
 * a self-contained data: URL (no network, no file access), so `loadURL` can
 * never itself fail on a torn install.
 */

import { previousAppImage } from './previous-appimage'

export interface RendererLoadErrorDetails {
  /** Display language for recovery when the renderer cannot load. */
  locale?: string
  failure?: 'gpuCrashLoop' | 'repeatedLoad' | 'terminated' | 'incomplete'
  terminationReason?: string | undefined
  exitCode?: number | string | undefined
  /** Chromium error code, e.g. -6 (ERR_FILE_NOT_FOUND) or its name. */
  errorCode?: number | string | undefined
  /** Human description of the failure, e.g. the renderer bundle is torn. */
  errorDescription?: string
  /** Page heading; defaults to the load-failure title. A terminated-renderer notice supplies its own. */
  title?: string
  /** The URL that failed to load, when known. */
  url?: string
  /** Module files index.html declares but that are missing on disk. */
  missingAssets?: string[]
  /** Repair command hint, e.g. `hermes desktop --force-build`. */
  repairHint?: string
  /**
   * URL to navigate to when the user clicks Reload. On a data: page
   * `location.reload()` would just re-render the error page, so recovery
   * must target the real renderer URL. Omitted → the button reloads in
   * place (harmless: the caller's load-failure policy re-surfaces).
   */
  reloadUrl?: string
  /** The AppImage this version replaced, while it has never opened. */
  previousAppImage?: string | null
}

/**
 * Escape a ``JSON.stringify`` result for embedding inside an inline
 * ``<script>`` element.  JSON does not escape ``<``, ``>``, ``&`` (nor
 * U+2028/U+2029), so a reloadUrl containing ``</script><script>…`` would
 * terminate the script block and let an attacker-controlled URL inject
 * markup/script into the error page.
 */
function escapeInlineScriptJson(value: string): string {
  return value
    .replace(/</g, '\\u003c')
    .replace(/>/g, '\\u003e')
    .replace(/&/g, '\\u0026')
    .replace(/\u2028/g, '\\u2028')
    .replace(/\u2029/g, '\\u2029')
}

// Chromium refuses a data: document's navigation to a file: URL ("Not allowed to load local
// resource"), so on a packaged install the page's own location.replace never leaves the error
// page. Each click therefore also sets a title starting with this prefix (unique per click, so a
// second click after a failed reload is seen too), and the main process, which may load any URL,
// performs the reload when it sees one; see armMainProcessReload.
export const RELOAD_REQUEST_TITLE = 'hermes-recovery:reload'

function reloadButtonJs(details: RendererLoadErrorDetails, label: string): string {
  const target = details.reloadUrl
    ? `{ document.title = ${JSON.stringify(RELOAD_REQUEST_TITLE)} + Date.now(); location.replace(${escapeInlineScriptJson(JSON.stringify(details.reloadUrl))}) }`
    : 'location.reload()'

  return (
    `<button id="reload" type="button">${label}</button>\n` +
    `  <script>document.getElementById("reload").addEventListener("click", () => ${target})</script>`
  )
}

function escapeHtml(value: unknown): string {
  return String(value ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
}

function missingAssetsList(missingAssets: string[] | undefined, russian: boolean): string {
  const assets = (missingAssets ?? []).slice(0, 5)

  if (assets.length === 0) {
    return ''
  }

  const items = assets.map(asset => `<li><code>${escapeHtml(asset)}</code></li>`).join('')

  if (russian) {
    return `<p>Отсутствуют файлы приложения (всего: ${missingAssets!.length}, показано: ${assets.length}).</p><ul>${items}</ul>`
  }

  return (
    `<p>The renderer bundle is missing ${missingAssets!.length} module file(s) ` +
    `(first ${assets.length} shown) — the last update replaced the app while ` +
    `its files were locked.</p><ul>${items}</ul>`
  )
}

function failureDescription(details: RendererLoadErrorDetails, russian: boolean): string {
  const reason = details.terminationReason || 'unknown'

  const reasonRu: Record<string, string> = {
    'clean-exit': 'процесс завершён', 'abnormal-exit': 'нештатное завершение', killed: 'процесс остановлен',
    crashed: 'сбой процесса', oom: 'нехватка памяти', 'launch-failed': 'ошибка запуска',
    'integrity-failure': 'нарушение целостности', unknown: 'неизвестна'
  }

  const count = details.missingAssets?.length ?? 0

  switch (details.failure) {
    case 'gpuCrashLoop':
      return russian
        ? 'Окно приложения несколько раз аварийно закрылось. Перезапуск без графического ускорения не помог (Windows STATUS_STACK_BUFFER_OVERRUN / 0xC0000409).'
        : 'The desktop renderer crashed repeatedly (Windows STATUS_STACK_BUFFER_OVERRUN / 0xC0000409). GPU fallback could not recover the window.'

    case 'repeatedLoad':
      return russian
        ? 'После обновления окно приложения не загрузилось даже после нескольких попыток.'
        : 'The desktop renderer failed to load repeatedly after the update.'
    case 'terminated': {
      const exit = details.exitCode === undefined ? '' : `, ${russian ? 'код выхода' : 'exit code'} ${details.exitCode}`

      return russian
        ? `Окно неожиданно закрылось (причина: ${Object.hasOwn(reasonRu, reason) ? reasonRu[reason] : reason}${exit}). Ваши чаты сохранены. Нажмите «Загрузить снова», чтобы продолжить.`
        : `The desktop UI process was terminated unexpectedly (reason: ${reason}${exit}). Your sessions and the background gateway are unaffected — reload to continue.`
    }

    case 'incomplete':
      return russian
        ? 'После последнего обновления в приложении отсутствуют файлы.'
        : `The desktop renderer bundle is incomplete after the last update (${count} missing file(s)).`

    default:
      return details.errorDescription || (russian ? 'Не удалось загрузить окно приложения.' : 'The desktop renderer failed to load.')
  }
}

function previousAppImageHelp(file: RendererLoadErrorDetails['previousAppImage'], russian: boolean): string {
  if (file && russian) {
    return `<p>Предыдущая версия сохранена в <code>${escapeHtml(file)}</code>. Чтобы вернуться к ней, ` +
      'закройте Hermes и откройте этот файл. Для выхода выберите <b>Quit Hermes</b> в меню значка Hermes ' +
      'в области уведомлений. Если значка нет, нажмите Alt+F4. Если появится сообщение, что уже установлена ' +
      'более новая версия, выберите «Продолжить без изменения ссылок» (<b>Continue without changing links</b>).</p>'
  }

  return file
    ? `<p>The version you had is still at <code>${escapeHtml(file)}</code>. To go back, quit Hermes and ` +
        'open that file. To quit, choose <b>Quit Hermes</b> in its tray menu, or press Alt+F4 if it has no tray ' +
        'icon. If it says a newer version is already installed, choose <b>Continue without changing links</b>.</p>'
    : ''
}

/**
 * Build the self-contained error page. Deliberately dependency-free: no
 * stylesheets, no images, no fetch — a data: URL must render from a blank
 * origin with zero network access.
 */
export function buildRendererLoadErrorPage(details: RendererLoadErrorDetails = {}): string {
  const code =
    details.errorCode === undefined || details.errorCode === null ? '' : ` (${escapeHtml(details.errorCode)})`

  const russian = /^ru(?:[-_]|$)/i.test(details.locale ?? '')
  const appName = 'Hermes'

  const title = escapeHtml(details.title || (details.failure === 'terminated'
    ? russian ? `Окно приложения «${appName}» закрылось` : `${appName} desktop UI was terminated`
    : russian ? `Не удалось открыть приложение «${appName}»` : `${appName} couldn’t start the desktop UI`))

  const description = escapeHtml(failureDescription(details, russian))
  const url = details.url ? `<p><code>${escapeHtml(details.url)}</code></p>` : ''

  const command = details.repairHint ? `<code>${escapeHtml(details.repairHint)}</code>` : ''
  const repair = command ? `<p>${russian ? 'Команда восстановления' : 'Repair with'}: ${command}</p>` : ''
  // Only a broken install is repaired by rebuilding; a terminated UI process just needs a restart.
  const help = russian
    ? `Если ошибка повторится, проверьте <code>logs/desktop.log</code>${command ? `, выполните ${command}` : ''} и перезапустите приложение.`
    : `If this keeps happening, check <code>logs/desktop.log</code>${command ? ` and try ${command}, then` : ' and'} restart the app.`

  return `<!doctype html>
<html lang="${russian ? 'ru' : 'en'}">
<head>
<meta charset="utf-8">
<title>${title}</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    min-height: 100vh;
    display: flex;
    align-items: center;
    justify-content: center;
    background: #0b0e14;
    color: #e6e6e6;
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  }
  main {
    max-width: 560px;
    padding: 32px;
    border: 1px solid #2b2f3a;
    border-radius: 12px;
    background: #11151d;
  }
  h1 { font-size: 18px; margin: 0 0 12px; }
  p { font-size: 14px; line-height: 1.5; margin: 8px 0; }
  code {
    font-family: ui-monospace, "Cascadia Code", Consolas, monospace;
    font-size: 12px;
    background: #1a1f2a;
    padding: 2px 6px;
    border-radius: 4px;
    word-break: break-all;
  }
  ul { margin: 8px 0; padding-left: 20px; font-size: 13px; }
  button {
    margin-top: 16px;
    padding: 8px 18px;
    border: 0;
    border-radius: 6px;
    background: #4f7cff;
    color: #fff;
    font-size: 14px;
    cursor: pointer;
  }
  button:hover { background: #6b90ff; }
</style>
</head>
<body>
<main>
  <h1>${title}</h1>
  <p>${description}${code}</p>
  ${url}
  ${missingAssetsList(details.missingAssets, russian)}
  ${repair}
  ${previousAppImageHelp(details.previousAppImage, russian)}
  <p>${help}</p>
  ${reloadButtonJs(details, russian ? 'Загрузить снова' : 'Reload')}
</main>
</body>
</html>`
}

/** Minimal structural surface of BrowserWindow used here. */
export interface LoadErrorWindowLike {
  loadURL: (url: string) => Promise<unknown>
  webContents?: {
    on: (
      event: 'page-title-updated',
      listener: (event: { preventDefault: () => void }, title: string) => void
    ) => unknown
  }
}

// The URL each window's error page reloads to. One listener per window, installed on the first
// error page; a later page replaces the target, so repeated failures never stack listeners.
const reloadTargets = new WeakMap<object, string>()

function armMainProcessReload(win: LoadErrorWindowLike, reloadUrl: string): void {
  const contents = win.webContents

  if (!contents) {
    return
  }

  if (!reloadTargets.has(contents)) {
    contents.on('page-title-updated', (event, title) => {
      if (!title.startsWith(RELOAD_REQUEST_TITLE)) {
        return
      }

      event.preventDefault()
      const target = reloadTargets.get(contents)

      if (target) {
        void win.loadURL(target).catch(() => undefined)
      }
    })
  }

  reloadTargets.set(contents, reloadUrl)
}

const DATA_URL_PREFIX = 'data:text/html;charset=utf-8,'

/**
 * Load the visible error page into a window, replacing the white screen.
 * Always resolves — loadURL is the one call that could reject, and a
 * rejection must not be allowed to turn the recovery surface itself blank.
 */
export async function loadRendererLoadErrorPage(
  win: LoadErrorWindowLike,
  details: RendererLoadErrorDetails = {}
): Promise<void> {
  const url = `${DATA_URL_PREFIX}${encodeURIComponent(buildRendererLoadErrorPage({ previousAppImage: previousAppImage(), ...details }))}`

  if (details.reloadUrl) {
    armMainProcessReload(win, details.reloadUrl)
  }

  try {
    await win.loadURL(url)
  } catch {
    // The white screen is strictly better than an unhandled rejection here;
    // the log line from the caller still tells the story.
  }
}
