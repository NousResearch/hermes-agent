// Exercise the registered Dashboard page in Node. The SDK, hooks, and transports
// are doubles; the create/nudge/refresh/live-event handlers and banner are from the bundle.
const { strict: assert } = require('node:assert');
const { readFileSync } = require('node:fs');
const { runInNewContext } = require('node:vm');
const { test } = require('node:test');
const source = readFileSync(process.argv[2], 'utf8');
const receipt = JSON.parse(readFileSync(0, 'utf8'));
assert.ok(receipt.created.warning, 'expected the no-gateway create response');
const settle = () => new Promise(resolve => setImmediate(resolve));

async function dashboard() {
  let page, slot = 0, refreshError = null, socket;
  const state = [], effects = [], calls = [], timers = [];
  const tree = (type, props, ...children) => ({ type, props, children });
  const sameDeps = (a, b) => a && b && a.length === b.length && a.every((v, i) => Object.is(v, b[i]));
  const useMemo = (fn, deps) => {
    const i = slot++;
    if (!sameDeps(state[i]?.deps, deps)) state[i] = { value: fn(), deps };
    return state[i].value;
  };
  const hooks = {
    useState(initial) {
      const i = slot++;
      if (!(i in state)) state[i] = typeof initial === 'function' ? initial() : initial;
      return [state[i], v => { state[i] = typeof v === 'function' ? v(state[i]) : v; }];
    },
    useRef(v) {
      const i = slot++;
      return state[i] ||= { current: v };
    },
    useMemo, useCallback: (fn, deps) => useMemo(() => fn, deps),
    useEffect(fn, deps) {
      const i = slot++, previous = state[i];
      if (sameDeps(previous?.deps, deps)) return;
      const record = state[i] = { deps };
      effects.push(() => {
        previous?.cleanup?.();
        record.cleanup = fn();
      });
    },
  };
  let response = {};
  const sdk = {
    React: { ...hooks, Component: class {}, createElement: tree }, hooks, components: {}, utils: {},
    async buildWsUrl() { return 'ws://example.invalid/'; },
    async fetchJSON(url, options) {
      const path = new URL(url, 'http://example.invalid').pathname.replace('/api/plugins/kanban/', '');
      calls.push([options?.method || 'GET', path]);
      if (path === 'config') return {};
      if (path === 'boards') return { boards: [] };
      if (path === 'board') {
        if (refreshError) throw new Error(refreshError);
        return receipt.board;
      }
      if (path === 'tasks' || path === 'dispatch') return response;
      throw Error('unexpected request: ' + url);
    },
  };
  runInNewContext(source, { window: { __HERMES_PLUGIN_SDK__: sdk,
    __HERMES_PLUGINS__: { register(_name, component) { page = component; } } }, URLSearchParams,
    WebSocket: class { constructor() { socket = this; } },
    setTimeout(fn) { timers.push(fn); return timers.length; }, clearTimeout() {},
  });
  const render = () => { slot = 0; return page(); };
  render();
  effects.splice(0).forEach(fn => fn()); await settle();
  render(); effects.splice(0).forEach(fn => fn()); await settle();
  assert.equal(typeof socket?.onmessage, 'function');
  const find = (node, predicate) => node && typeof node === 'object' &&
    (Array.isArray(node) ? node.map(child => find(child, predicate)).find(Boolean) :
      predicate(node) ? node : node.children.map(child => find(child, predicate)).find(Boolean));
  const component = name => find(render(), node => node.type?.name === name);
  const banner = () => find(render(), n => n.type === 'div' && n.props?.className?.includes('text-destructive'))?.children[0];
  return {
    banner, calls,
    create: async (reply, failRefresh) => {
      refreshError = failRefresh;
      response = reply;
      await component('BoardColumns').props.onCreate(receipt.payload); await settle();
    },
    nudge: async warning => {
      response = { warning }; component('BoardToolbar').props.onNudgeDispatch(); await settle();
    },
    refresh: async () => {
      const bar = component('BoardToolbar');
      const button = find(bar.type(bar.props), node => node.children.includes('Refresh'));
      await button.props.onClick({ type: 'click' }); await settle();
    },
    createdEvent: async () => {
      const before = calls.length;
      socket.onmessage({ data: JSON.stringify({ events: [{ kind: 'created', task_id: receipt.created.task.id }] }) });
      assert.equal(timers.length, 1);
      timers.shift()(); await settle();
      assert.deepEqual(calls.slice(before), [['GET', 'board']]);
    },
  };
}

test('creation warning survives its successful board refresh', async () => {
  const d = await dashboard();
  const before = d.calls.length;
  await d.create(receipt.created);
  assert.deepEqual(d.calls.slice(before), [['POST', 'tasks'], ['GET', 'board'], ['GET', 'boards']]);
  assert.equal(d.banner(), 'Task created, but: ' + receipt.created.warning);
});
test('nudge warning survives its refresh, but an explicit Refresh clears it', async () => {
  const d = await dashboard(); await d.nudge('Nudge needs gateway');
  assert.equal(d.banner(), 'Nudge needs gateway');
  await d.refresh(); assert.equal(d.banner(), undefined);
});
test('the created event for the same card does not clear its warning', async () => {
  const d = await dashboard();
  await d.create(receipt.created);
  await d.createdEvent();
  assert.equal(d.banner(), 'Task created, but: ' + receipt.created.warning);
});
test('create without a warning clears old feedback; a failed refresh reports the failure', async () => {
  const d = await dashboard(); await d.nudge('Nudge needs gateway');
  await d.create({ task: receipt.created.task }); assert.equal(d.banner(), undefined);
  await d.create(receipt.created, 'board unavailable'); assert.equal(d.banner(), 'board unavailable');
});
