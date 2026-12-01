import { createLauncher } from '../lib/launcher.js';

const handler = createLauncher({
  getSandbox: async opts => {
    const { Sandbox } = await import('@vercel/sandbox');
    return Sandbox.get(opts);
  }
});

export async function POST(request) {
  return handler(request);
}
export function GET() {
  return Response.json({ error: 'Método não permitido' }, { status: 405, headers: { Allow: 'POST', 'Cache-Control': 'no-store' } });
}
