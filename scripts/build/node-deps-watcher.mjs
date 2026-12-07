// The lock watcher (node-deps-lock.mjs runWatched): kills the child the relay started, with
// everything it started, once the lock is no longer `token`'s. Started by the relay in a session
// of its own; the child's pid arrives on stdin once the relay has started it, and the watcher ends
// with the relay (stdin closes). Arguments: lock, token, poll interval in ms[, relay pid].
import { execFileSync, spawnSync } from 'node:child_process'
import { readdirSync, readFileSync } from 'node:fs'

const [lock, token, every, relay] = process.argv.slice(2);
const relayPid = relay ? Number(relay) : undefined;
let root;
let pending = false;
const lost = () => { try { return !readFileSync(lock, 'utf8').includes(token) } catch (error) { return error.code === 'ENOENT' } };
function parents() {
  const table = new Map();
  if (process.platform === 'linux') {
    for (const pid of readdirSync('/proc')) {
      if (!/^[0-9]+$/.test(pid)) continue;
      try {
        const stat = readFileSync('/proc/' + pid + '/stat', 'utf8');
        table.set(Number(pid), Number(stat.slice(stat.lastIndexOf(')') + 2).split(' ')[1]));
      } catch {
        // Exited while the table was read.
      }
    }
  } else {
    for (const line of execFileSync('ps', ['-A', '-o', 'pid=,ppid='], { encoding: 'utf8' }).split('\n')) {
      const [pid, ppid] = line.trim().split(/\s+/).map(Number);
      if (pid) table.set(pid, ppid);
    }
  }
  return table;
}
function tree(roots) {
  let table;
  try { table = parents() } catch { return new Set(roots) }
  const found = new Set(roots);
  for (let grew = true; grew;) {
    grew = false;
    for (const [pid, ppid] of table) if (found.has(ppid) && !found.has(pid)) { found.add(pid); grew = true }
  }
  return found;
}
function relayChildren() {
  if (process.platform === 'win32' || !relayPid) return [];
  try {
    const found = [];
    for (const [pid, ppid] of parents()) {
      if (ppid === relayPid && pid !== process.pid) found.push(pid);
    }
    return found;
  } catch {
    return [];
  }
}
const signal = (pid, name) => {
  try {
    process.kill(pid, name)
  } catch {
    // Already gone.
  }
};
function end(roots) {
  if (process.platform === 'win32') {
    for (const pid of roots) spawnSync('taskkill', ['/pid', String(pid), '/T', '/F'], { stdio: 'ignore' }); // NOSONAR -- win32 system binary via PATH by design; dev-only watcher
  } else {
    const seen = new Set();
    for (let fresh = [...roots]; fresh.length; fresh = [...tree(roots)].filter(pid => !seen.has(pid))) {
      for (const pid of fresh) { seen.add(pid); signal(pid, 'SIGSTOP') }
    }
    for (const pid of seen) signal(pid, 'SIGKILL');
  }
  process.exit(0);
}
const tick = () => {
  if (!lost()) return;
  if (root) return end([Number(root)]);
  const children = relayChildren();
  if (children.length) return end(children);
  pending = true;
};
let input = '';
process.stdin.on('data', data => {
  input += data;
  if (root === undefined && input.includes('\n')) { root = input.split('\n')[0]; if (pending) end([Number(root)]) }
}).on('end', () => process.exit(0));
if (lost()) process.exit(0);
setInterval(tick, Number(every));
process.stdout.on('error', () => {});
process.stdout.write('ready\n');
