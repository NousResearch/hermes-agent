import { createLauncher } from '../lib/launcher.js';

const handler = createLauncher({ getSandbox: async () => { throw new Error('Sandbox unavailable on login route'); } });

export async function POST(request) {
  return handler(request);
}
export function GET() {
  return Response.json({ error: 'Método não permitido' }, { status: 405, headers: { Allow: 'POST', 'Cache-Control': 'no-store' } });
}
