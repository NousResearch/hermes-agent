import { docsIndex } from '@/lib/llms';

export const dynamic = 'force-static';

export function GET() {
  return new Response(docsIndex(), { headers: { 'Content-Type': 'text/plain; charset=utf-8' } });
}
