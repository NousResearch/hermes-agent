import { markdown } from '@/lib/markdown';
import { source } from '@/lib/source';
import { LOCALES, type Locale } from '@/lib/urls';

interface Context { params: Promise<{ slug?: string[] }> }

export async function GET(_request: Request, { params }: Context) {
  const { slug = [] } = await params;
  const first = slug[0];
  const locale: Locale = first && (LOCALES as readonly string[]).includes(first) && first !== 'en' ? first as Locale : 'en';
  const slugs = locale === 'en' ? slug : slug.slice(1);
  const page = source.getPage(slugs.length === 1 && slugs[0] === 'index' ? [] : slugs, locale);
  if (!page) return new Response('Page not found', { status: 404 });
  return new Response(await markdown.page(page), {
    headers: {
      'Content-Type': 'text/markdown; charset=utf-8',
      'Content-Language': page.path.startsWith(`${locale}/`) ? locale : 'en',
      Vary: 'Accept',
    },
  });
}
