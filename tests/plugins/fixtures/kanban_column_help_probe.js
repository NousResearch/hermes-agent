// Behavioral probe for fallback column help text in plugins/kanban/dashboard/dist/index.js:
// executes the shipped bundle with minimal React/SDK stubs and an empty translation catalog (t = {}),
// renders Column for "scheduled" and "review", and verifies both the header title and subtitle.
// Run via: node kanban_column_help_probe.js <path-to-bundle>
const assert = require("assert");
const fs = require("fs");
const vm = require("vm");

const bundlePath = process.argv[2];
const src = fs.readFileSync(bundlePath, "utf8");

function h(type, props, ...children) {
  return { type, props: props || {}, children };
}
function findByClass(node, className) {
  if (!node || typeof node !== "object") return null;
  if (node.props && typeof node.props.className === "string") {
    const classes = node.props.className.split(/\s+/);
    if (classes.includes(className)) return node;
  }
  for (const child of node.children || []) {
    if (Array.isArray(child)) {
      for (const item of child) {
        const hit = findByClass(item, className);
        if (hit) return hit;
      }
    } else {
      const hit = findByClass(child, className);
      if (hit) return hit;
    }
  }
  return null;
}

let capturedColumn = null;
const marker = 'window.__HERMES_PLUGINS__.register("kanban", KanbanPage);';
assert(src.includes(marker), "plugin register call not found in bundle");
const instrumented = src.replace(marker, `${marker}\n  window.__CAPTURED_COLUMN__ = Column;`);

const sandbox = {
  console,
  setTimeout,
  clearTimeout,
  window: {
    __HERMES_PLUGIN_SDK__: {
      React: { createElement: h, Fragment: Symbol("Fragment"), Component: class Component {} },
      components: {
        Card: () => null,
        CardContent: () => null,
        Badge: () => null,
        Button: () => null,
        Input: () => null,
        Label: () => null,
        Select: () => null,
        SelectOption: () => null,
        Checkbox: () => null,
      },
      hooks: {
        useState: (init) => [typeof init === "function" ? init() : init, () => {}],
        useEffect: () => {},
        useCallback: (fn) => fn,
        useMemo: (fn) => fn(),
        useRef: (init) => ({ current: init }),
      },
      utils: {
        cn: (...parts) => parts.filter(Boolean).join(" "),
        timeAgo: () => "",
      },
      useI18n: () => ({ t: {}, locale: "en" }),
    },
    __HERMES_PLUGINS__: { register() {} },
    __CAPTURED_COLUMN__: null,
  },
  document: { addEventListener() {}, removeEventListener() {} },
};

vm.runInNewContext(instrumented, sandbox, { filename: bundlePath });
capturedColumn = sandbox.window.__CAPTURED_COLUMN__;
assert.strictEqual(typeof capturedColumn, "function", "Column component not captured");

const expected = {
  scheduled: "Waiting on a known time delay or scheduled follow-up",
  review: "Implementation complete — awaiting review",
};

for (const [colName, helpText] of Object.entries(expected)) {
  const tree = capturedColumn({
    column: { name: colName, tasks: [] },
    selectedIds: new Set(),
    allTasks: [],
    onMove() {},
    onCreate() {},
  });
  const header = findByClass(tree, "hermes-kanban-column-header");
  const sub = findByClass(tree, "hermes-kanban-column-sub");
  assert(header, `missing header for column ${colName}`);
  assert(sub, `missing sub for column ${colName}`);
  assert.strictEqual(header.props.title, helpText, `${colName} header title mismatch`);
  assert.strictEqual(sub.children[0], helpText, `${colName} subtitle mismatch`);
}

console.log("PASS");
