import { Sandbox } from '@vercel/sandbox';
import { createLauncher } from '../lib/launcher.js';

const handler = createLauncher({ getSandbox: opts => Sandbox.get(opts) });

export async function POST(request) {
  return handler(request);
}

export function GET() {
  return Response.json({ error: 'Método não permitido' }, { status: 405, headers: { Allow: 'POST', 'Cache-Control': 'no-store' } });
}
