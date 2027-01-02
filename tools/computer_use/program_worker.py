"""Private synchronous JSON-lines worker. Run by program.Runtime with -I -S."""

import json
import sys


# Returned only to Python. No request, queue, evaluator or reset function is
# reachable by global scripts. Only explicitly invoked notebook functions and
# variables should carry behavior from one cell to another.
_BOOTSTRAP = r"""
(() => {
    'use strict';
    const run = eval, compile = Function;
    delete globalThis.eval;
    delete Function.prototype.constructor;
    delete (function*(){}).constructor.prototype.constructor;
    delete globalThis.Function;
    delete globalThis.Promise;
    delete globalThis.queueMicrotask;
    delete globalThis.AsyncDisposableStack;
    delete globalThis.FinalizationRegistry;
    delete globalThis.Atomics;
    delete Array.fromAsync;

    // Merely saving JSON.stringify is insufficient: it still looks up
    // inherited toJSON, and even push can invoke an inherited index setter.
    // Lock the intrinsics, not the global object (var/function live there).
    const seen = new Set([globalThis]);
    function lock(value) {
        if (value === null || !['object','function'].includes(typeof value) || seen.has(value)) return;
        seen.add(value);
        lock(Object.getPrototypeOf(value));
        for (const key of Reflect.ownKeys(value)) {
            const d = Object.getOwnPropertyDescriptor(value, key);
            lock(d.value); lock(d.get); lock(d.set);
        }
        Object.freeze(value);
    }
    lock(compile);
    lock((function*(){})());
    // Iterator prototypes are not all reachable through constructors.
    lock([].values());
    lock(''[Symbol.iterator]());
    lock(''.matchAll(/x/g));
    lock(new Set().values());
    lock(new Map().values());
    if (typeof Iterator !== 'undefined') {
        lock(Iterator.from({next(){ return {done:true}; }}));
        lock([].values().map(x => x));
    }
    const globalProto = Object.getPrototypeOf(globalThis);
    for (const key of Reflect.ownKeys(globalThis)) {
        const value = globalThis[key];
        lock(value);
        Object.defineProperty(globalThis, key, {value, writable:false, configurable:false});
    }

    const next = (function*(){})().next;
    const checkpoint = Symbol(), waitCheckpoint = Symbol();
    let cell, pending;
    const names = ['windows','target','elements','ax','tree','state','find','verify','emit',
                   'step','shot','refresh','live','bind','bindApp','click','double','move','press','key','type',
                   'scroll','wait','drag'];
    for (const name of names) {
        Object.defineProperty(globalThis, name, {
            get: () => cell[name],
            set: name === 'state' ? value => { cell.state = value; } : undefined,
        });
    }
    function jsonOnly(_, value) {
        if (typeof value === 'number' && !Number.isFinite(value) ||
            typeof value === 'undefined' || typeof value === 'function' ||
            typeof value === 'symbol' || typeof value?.then === 'function')
            throw Error('expected JSON values');
        return value;
    }
    return ({code, elements, state, windows, target, resume}) => {
        if (resume) {
            if (!pending) throw Error('no suspended program');
            return pending(elements, windows, target);
        }
        if (pending) throw Error('unfinished program');
        // Reject async syntax even for discarded rejections. Parse a copy
        // with invalid tokens so comments and string literals still work.
        if (/\b(async|import)\b/.test(code)) {
            try { new compile(code.replace(/\b(async|import)\b/g, '@')); }
            catch { throw Error('async programs are not supported'); }
        }
        const steps = [], output = [];
        let verify = null, active = true, iterator, waitLabel = null;
        function check() {
            if (!active) throw Error('inactive notebook helper');
        }
        function step(value) {
            check();
            steps.push(value);
        }
        function drag(...args) {
            const points = args.length === 1 && Array.isArray(args[0]) ? args[0] : args;
            if (points.some(Array.isArray) && !points.every(p => Array.isArray(p) && p.length === 2))
                throw Error('expected coordinate pairs');
            const coords = points.flat();
            if (coords.length < 4 || coords.length % 2 || !coords.every(Number.isFinite))
                throw Error('drag requires at least two coordinate pairs');
            const path = [];
            for (let i = 0; i < coords.length; i += 2) path.push(coords.slice(i, i+2));
            step(path.length === 2
                ? {action:'drag', from_coordinate:path[0], to_coordinate:path[1]}
                : {action:'drag', path});
        }
        cell = {
            elements, ax:elements, state, windows, target,
            tree: elements.map(e => `- [${e.index}] ${e.role} ${e.label}`).join('\n'),
            find: query => cell.elements.filter(e => {
                const text = [e.role,e.label,e.description,e.value].join(' ');
                return query instanceof RegExp ? (String(e.label || "").search(query) >= 0 || text.search(query) >= 0)
                    : text.toLowerCase().includes(query.toLowerCase());
            }),
            verify: re => {
                check();
                if (!(re instanceof RegExp)) throw Error('verify requires a RegExp');
                verify = [re.source, re.flags];
            },
            emit: (...values) => { check(); output.push(...values); },
            shot: () => {}, step, drag,
            refresh: label => {
                if (waitLabel !== null) throw Error('yield each labeled refresh');
                if (label === undefined) return iterator ? checkpoint : undefined;
                check();
                if (!iterator || typeof label !== 'string' || !label.trim())
                    throw Error('use yield refresh("label") inside live()');
                if ([...label].length > 120) throw Error('refresh label exceeds 120 characters');
                waitLabel = label;
                return waitCheckpoint;
            },
            live: factory => {
                check();
                if (iterator) throw Error('use one live generator per cell');
                iterator = factory();
                if (!iterator) throw Error('expected live(function*(){...})');
                active = false;  // No queued inputs after live() outside the generator.
            },
            bind: (pid,window_id) => step({action:'bind', pid, window_id}),
            bindApp: () => {
                check();
                const window = Object.freeze({...target});
                // Use the current cell's queue, never the defining cell's stale step closure.
                return Object.freeze({...window, press: (label, role=null) =>
                    cell.step({action:'bound_press', window, label, role})});
            },
            click: (x,y) => step({action:'click', coordinate:[x,y]}),
            double: (x,y) => step({action:'double_click', coordinate:[x,y]}),
            move: (x,y) => step({action:'move', coordinate:[x,y]}),
            press: element => step({action:'click', element}),
            key: keys => step({action:'key', keys}),
            type: text => step({action:'type', text}),
            scroll: (direction, amount=1) => step({action:'scroll', direction, amount}),
            wait: ms => step({action:'wait', seconds:ms/1000}),
        };
        const result = run(code);
        active = false;
        if (typeof result?.then === 'function') throw Error('async programs are not supported');
        function advance(rows, inventory, binding) {
            if (pending) {
                steps.length = 0;
                cell.elements = cell.ax = rows;
                cell.windows = inventory;
                cell.target = binding;
                cell.tree = rows.map(e => `- [${e.index}] ${e.role} ${e.label}`).join('\n');
            }
            active = true;
            pending = undefined;
            waitLabel = null;
            if (iterator) {
                const part = next.call(iterator, rows);
                if (part.done && waitLabel !== null) throw Error('use yield refresh("label") inside live()');
                if (!part.done) {
                    if (part.value !== (waitLabel === null ? checkpoint : waitCheckpoint)) throw Error('expected yield refresh()');
                    pending = advance;
                }
            }
            active = false;  // No inputs from getters during serialization.
            return encode();
        }
        return advance();
        function encode() {
            const encoded = JSON.stringify([steps, cell.state, output, verify, !!pending, waitLabel], jsonOnly);
            // Ordinary vars/functions are data descriptors. A global getter or
            // inherited setter could instead run on the next variable lookup.
            if (Object.getPrototypeOf(globalThis) !== globalProto)
                throw Error('global prototype changes are not supported');
            for (const key of Reflect.ownKeys(globalThis)) {
                if (!names.includes(key) && !('value' in Object.getOwnPropertyDescriptor(globalThis, key)))
                    throw Error('global accessors are not supported');
            }
            return encoded;
        }
    };
})()
"""


def _worker() -> None:
    sys.path.append(sys.argv[1])
    import quickjs  # health: allow PLC0415 -- only this isolated worker loads the optional engine

    ctx = quickjs.Context()
    ctx.set_memory_limit(16 << 20)
    ctx.set_max_stack_size(512 << 10)
    ctx.set_time_limit(0.5)
    try:
        plan = ctx.eval(_BOOTSTRAP)
        for line in sys.stdin.buffer:
            result = plan(ctx.parse_json(line.decode('utf-8')))
            if ctx.execute_pending_job():
                raise ValueError('async programs are not supported')
            raw = result.encode('utf-8')
            if len(raw) > 64 << 10:
                raise ValueError('program result exceeds 64 KiB')
            sys.stdout.buffer.write(raw + b'\n')
            sys.stdout.buffer.flush()
    except (quickjs.JSException, ValueError) as exc:
        print(json.dumps(str(exc)[:512]), flush=True)
        sys.exit(1)


if __name__ == '__main__':
    _worker()
