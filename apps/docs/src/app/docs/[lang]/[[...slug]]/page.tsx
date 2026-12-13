import { DocumentPage, documentMetadata } from '@/components/document-page';
import { DocumentShell } from '@/components/site-shell';
import { routeLocale } from '@/lib/i18n';

interface Props { params: Promise<{ lang: string; slug?: string[] }> }

export const dynamic = 'force-static';

export async function generateMetadata({ params }: Props) {
  const { lang, slug } = await params;
  return documentMetadata(slug, routeLocale(lang));
}

export default async function Page({ params }: Props) {
  const { lang, slug } = await params;
  const locale = routeLocale(lang);
  return (
    <DocumentShell locale={locale}>
      <DocumentPage slugs={slug} locale={locale} />
    </DocumentShell>
  );
}