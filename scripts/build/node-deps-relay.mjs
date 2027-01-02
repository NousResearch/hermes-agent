// The relay node-deps-lock.mjs runWatched blocks on: starts the lock watcher, then the child that
// writes the trees once the watcher has started, and exits with the child's status (128 + n for a
// signal). Arguments: lock, token, poll interval in ms, then the child's file and arguments.
import { spawn } from 'node:child_process'
import { readFileSync } from 'node:fs'
import { constants } from 'node:os'
import { fileURLToPath } from 'node:url'

const [lock, token, every, file, ...args] = process.argv.slice(2);
let signalled = false;
let child;
for (const name of ['SIGINT', 'SIGTERM', 'SIGHUP']) {
  process.on(name, () => {
    signalled = true;
    if (!child) process.exit(128 + (constants.signals[name] ?? 0));
  });
}
const parent = process.ppid;
setInterval(() => {
  if (!signalled && process.ppid !== parent) {
    signalled = true;
    if (child) child.kill('SIGTERM');
    else process.exit(143);
  }
}, 200);
const lost = () => {
  try {
    return !readFileSync(lock, 'utf8').includes(token);
  } catch (error) {
    return error.code === 'ENOENT';
  }
};
// The watcher starts first: a child that writes the trees never runs unwatched.
const watch = spawn(
  process.execPath,
  [fileURLToPath(new URL('./node-deps-watcher.mjs', import.meta.url)), lock, token, every, String(process.pid)],
  { stdio: ['pipe', 'pipe', 'inherit'], detached: process.platform !== 'win32', windowsHide: true }
);
// A watcher that has died since (EPIPE) must not crash the relay and leave the child unreaped.
watch.stdin.on('error', () => {});
watch.on('error', error => {
  console.error('node-deps: cannot start the lock watcher, so ' + file + ' did not run (' + error.message + ')');
  process.exit(127);
});
let started = false;
const startChild = () => {
  if (started) return;
  started = true;
  if (lost()) process.exit(1);
  child = spawn(file, args, { stdio: 'inherit' });
  if (child.pid) watch.stdin.write(child.pid + '\n');
  child.on('error', error => { console.error(error.message); process.exit(127) });
  child.on('exit', (code, signal) => process.exit(code ?? 128 + (constants.signals[signal] ?? 0)));
};
let ready = '';
watch.stdout.on('data', data => {
  ready += data;
  if (!started && ready.includes('\n')) startChild();
});
watch.on('close', (code, signal) => {
  if (started) return;
  if (lost()) process.exit(1);
  console.error('node-deps: cannot start the lock watcher, so ' + file + ' did not run (exited with ' + (signal ?? code) + ')');
  process.exit(127);
});
