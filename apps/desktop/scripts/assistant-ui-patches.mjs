/**
 * Small performance fixes to the pinned @assistant-ui packages, applied as the bundler (or
 * Vitest) loads each file. Nothing under node_modules is edited.
 *
 * Every edit is anchored on the exact shipped text and must match once: a dependency bump that
 * moves or rewrites the code fails the build here instead of silently dropping the fix. When
 * that happens, check whether upstream fixed it and delete the entry, or re-anchor it.
 *
 * @type {Record<string, { find: string, replace: string }[]>}
 */
export const ASSISTANT_UI_PATCHES = {
  // The root client handed its descendants a new `{ clientRef, emit }` object on every store
  // flush. Context equality is by reference, so each streamed delta re-rendered every message
  // client in the thread. Both members are stable; keep the object stable too.
  '@assistant-ui/store/dist/useAui.js': [
    {
      find: `	const { methods, state } = useAssistantTapContextProvider({
		clientRef,
		emit
	}, function WithTapContext() {`,
      replace: `	const tapContext = useMemo(() => ({
		clientRef,
		emit
	}), [clientRef, emit]);
	const { methods, state } = useAssistantTapContextProvider(tapContext, function WithTapContext() {`
    }
  ]
}

/** The patched package file a module id names, or null. */
export function patchedFileOf(id) {
  const file = id.split('?', 1)[0].replaceAll('\\', '/')

  return Object.keys(ASSISTANT_UI_PATCHES).find(name => file.endsWith(`/node_modules/${name}`)) ?? null
}

/** `code` with every edit for `name` applied; throws unless each anchor matches exactly once. */
export function applyAssistantUiPatches(name, code) {
  return ASSISTANT_UI_PATCHES[name].reduce((source, { find, replace }) => {
    if (source.split(find).length !== 2) {
      throw new Error(
        `${name} no longer matches its patch in apps/desktop/scripts/assistant-ui-patches.mjs. ` +
          `Re-check the fix against the installed version. Expected exactly one:\n${find}`
      )
    }

    return source.replace(find, () => replace)
  }, code)
}

/** Vite/Rolldown plugin applying ASSISTANT_UI_PATCHES. */
export function assistantUiPatches() {
  return {
    name: 'hermes:assistant-ui-patches',
    /** @type {'pre'} */
    enforce: 'pre',
    transform: {
      filter: { id: /[\\/]node_modules[\\/]@assistant-ui[\\/]/ },
      /** @param {string} code @param {string} id */
      handler(code, id) {
        const name = patchedFileOf(id)

        return name ? { code: applyAssistantUiPatches(name, code), map: null } : null
      }
    }
  }
}
