/**
 * Small fixes to the pinned @assistant-ui packages, applied as the bundler (or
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
  ],
  // A child that updates itself while it is being committed (a message's composer does, on mount)
  // had that mark wiped right after, and stayed deaf to every later update: Edit started in the
  // runtime and the row never heard. Redrawing every message on each flush used to hide it, so
  // the store edit above needs this one. Clear the mark first, then commit.
  '@assistant-ui/tap/dist/hooks/useResources.js': [
    {
      find: `				commitResourceFiber(state.fiber);
				state.committedDeps = next.deps;
				state.committedValue = next.value;
				state.isDirty = false;`,
      replace: `				state.isDirty = false;
				commitResourceFiber(state.fiber);
				state.committedDeps = next.deps;
				state.committedValue = next.value;`
    }
  ],
  // The tail repair re-ran every escape pass over all settled prose on each flush. The output of
  // a settled run depends only on its text, so keep it while the same reply grows.
  '@assistant-ui/react-streamdown/dist/remend.js': [
    {
      find: `function tailBoundedRemend(text, options) {
`,
      replace: `const SETTLED_REPLIES_MAX = 4;
const SETTLED_REPLY_MIN_LENGTH = 2048;
const settledReplies = [];
/** The repaired prose runs of the reply \`text\` grew from, by start offset. \`out\` is null for an unchanged run, so no older text is kept alive. Slices compare as whole buffers; startsWith walks each character. */
function settledRunsOf(text) {
	const index = settledReplies.findIndex((reply) => text.slice(0, reply.text.length) === reply.text);
	const runs = index === -1 ? new Map() : settledReplies.splice(index, 1)[0].runs;
	settledReplies.push({ text, runs });
	if (settledReplies.length > SETTLED_REPLIES_MAX) settledReplies.shift();
	return runs;
}
function tailBoundedRemend(text, options) {
	const runs = options === void 0 && text.length >= SETTLED_REPLY_MIN_LENGTH ? settledRunsOf(text) : null;
	const repairSettled = (from, to) => {
		const known = runs?.get(from);
		if (known?.to === to) return known.out ?? text.slice(from, to);
		const run = text.slice(from, to);
		const out = remend(run, prefixOptions);
		runs?.set(from, { to, out: out === run ? null : out });
		return out;
	};
`
    },
    {
      find: 'out += remend(text.slice(cursor, from), prefixOptions) + text.slice(from, to);',
      replace: 'out += repairSettled(cursor, from) + text.slice(from, to);'
    },
    {
      find: 'out += remend(text.slice(cursor, openStart), prefixOptions);',
      replace: 'out += repairSettled(cursor, openStart);'
    },
    {
      find: 'return out + remend(text.slice(cursor, start), prefixOptions) + remend(text.slice(start), options);',
      replace: 'return out + repairSettled(cursor, start) + remend(text.slice(start), options);'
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
