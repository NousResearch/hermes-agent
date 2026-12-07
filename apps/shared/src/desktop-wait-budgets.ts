/**
 * Waits that Desktop's main process and its renderer must agree on.
 *
 * Both ends import these (main via a relative path: esbuild bundles electron/ without tsconfig
 * paths), so the main-process work that has to finish inside a renderer wait is checked against
 * the same number the renderer waits for, not a copy of it.
 */

/**
 * The primary backend's cold-boot wait. Main's spawn budget (DEFAULT_BACKEND_READY_TIMEOUT_MS in
 * electron/backend-health.ts) and the renderer's boot await (src/lib/with-timeout.ts) are both
 * this value: the renderer must out-wait main, or it flips to "not connected" and re-drives boot
 * while main is still mid-wait (#63454).
 */
export const BACKEND_BOOT_WAIT_TIMEOUT_MS = 180_000

/**
 * The renderer's wait for each bounded step of a source switch, sized for the cold dial of an SSH
 * source (see src/lib/with-timeout.ts). Main's SSH gateway attach flow ends inside it
 * (SSH_GATEWAY_CONNECT_DEADLINE_MS in electron/ssh-gateway-attach.ts).
 */
export const SOURCE_SWITCH_DIAL_TIMEOUT_MS = 135_000
