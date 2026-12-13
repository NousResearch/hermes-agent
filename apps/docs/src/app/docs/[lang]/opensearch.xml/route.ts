import { openSearchXml } from '../../../../../scripts/opensearch.mjs';
import { routeLocale } from '@/lib/i18n';

export const dynamic = 'force-static';

export async function GET(_request: Request, { params }: { params: Promise<{ lang: string }> }) {
  const lang = routeLocale((await params).lang);
  return new Response(openSearchXml(lang), {
    headers: { 'Content-Type': 'application/opensearchdescription+xml; charset=utf-8' },
  });
}