"""Render a macOS launchd job or discover aliases for an administrator-run Metal service."""

import argparse
import http.client
import json
import os
import plistlib
import re
import ssl
import sys

ROOT = '/private/var/db/hermes-metal'
HOST = '127.0.0.1'
PORT = 18080
KEY_ENV = 'SHARED_METAL_API_KEY'


def make_job(ram_gib: int, weights_gib: int, slots: int, reserve_gib: int, idle: int,
             *, router: bool = False) -> dict:
    """Budget against the largest complete model, including all its shards."""
    if not 1 <= weights_gib or slots not in (1, 2) or not 30 <= idle <= 86400:
        raise ValueError('check model size, slots (1 or 2), and idle seconds (30–86400)')
    if reserve_gib < max(4, (ram_gib + 3) // 4) or weights_gib + reserve_gib + 8 * slots > ram_gib:
        raise ValueError('reserve at least a quarter of RAM and allow 8 GiB per slot beyond weights')
    margin = str(reserve_gib * 1024)
    args = [
        f'{ROOT}/bin/llama-server', '--host', HOST, '--port', str(PORT),
        '--ssl-key-file', f'{ROOT}/tls.key', '--ssl-cert-file', f'{ROOT}/tls.crt',
        '--api-key-file', f'{ROOT}/clients.keys', '--offline', '--no-ui', '--no-agent',
        '--no-slots', '--no-mmproj', '--log-disable', '--no-cache-prompt',
        '--no-cache-idle-slots', '--cache-ram', '0', '--slot-prompt-similarity', '0',
        '--parallel', str(slots), '--ctx-size', str(65536 * slots), '--fit', 'on',
        '--fit-target', margin, '--sleep-idle-seconds', str(idle), '--jinja',
    ]
    if router:
        args.extend(['--models-preset', f'{ROOT}/models.ini', '--models-max', '1',
                     '--models-autoload', '--models-memory-margin', margin])
    else:
        args.extend(['--model', f'{ROOT}/models/model.gguf', '--alias', 'local'])
    return {
        'Label': 'org.hermesagent.shared-metal', 'UserName': '_hermesmetal',
        'ProgramArguments': args, 'WorkingDirectory': ROOT, 'RunAtLoad': True,
        'KeepAlive': True, 'ThrottleInterval': 60,
    }


def client_alias(model: object) -> dict:
    if not isinstance(model, str) or not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,63}', model):
        raise ValueError('use lowercase model IDs with letters, digits, underscores or hyphens')
    return {'provider': 'custom', 'model': model, 'base_url': f'https://{HOST}:{PORT}/v1',
            'key_env': KEY_ENV}


def discover() -> dict:
    """Require a trusted certificate and a per-user token; never follow redirects."""
    key = os.environ.get(KEY_ENV, '')
    if not re.fullmatch(r'[A-Za-z0-9_-]{32,256}', key):
        raise ValueError(f'set {KEY_ENV} to your assigned 32–256 character URL-safe token')
    conn = http.client.HTTPSConnection(HOST, PORT, context=ssl.create_default_context(), timeout=5)
    try:
        conn.request('GET', '/v1/models', headers={'Authorization': f'Bearer {key}'})
        reply = conn.getresponse()
        if reply.status != 200:
            raise ValueError(f'model discovery returned HTTP {reply.status}')
        raw = reply.read(4194305)
    finally:
        conn.close()
    if len(raw) > 4194304:
        raise ValueError('catalog exceeds 4 MiB')
    body = json.loads(raw)
    rows = body.get('data') if isinstance(body, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError('expected a nonempty model list')
    aliases = {}
    for row in rows:
        model = row.get('id') if isinstance(row, dict) else None
        entry = client_alias(model)
        aliases[f'metal-{model}'] = entry
    return aliases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--discover', action='store_true', help='print client YAML instead of a plist')
    mode.add_argument('--router', action='store_true', help='use a curated multi-model preset')
    parser.add_argument('--ram-gib', type=int, help='installed unified memory, rounded down')
    parser.add_argument('--weights-gib', type=int, help='largest model size, rounded up')
    parser.add_argument('--slots', type=int, default=1)
    parser.add_argument('--reserve-gib', type=int)
    parser.add_argument('--idle', type=int, default=300)
    args = parser.parse_args()
    try:
        if args.discover:
            aliases = discover()
            print('model_aliases:')
            for name, entry in sorted(aliases.items()):
                print(f'  {name}: {json.dumps(entry)}')
            return
        if args.ram_gib is None or args.weights_gib is None or args.reserve_gib is None:
            parser.error('provide --ram-gib, --weights-gib and --reserve-gib')
        job = make_job(args.ram_gib, args.weights_gib, args.slots, args.reserve_gib,
                       args.idle, router=args.router)
        sys.stdout.buffer.write(plistlib.dumps(job))
    except (ValueError, OSError, http.client.HTTPException, RecursionError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
