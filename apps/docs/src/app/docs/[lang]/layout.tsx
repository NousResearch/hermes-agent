import { SiteRoot } from '@/components/site-root';
import { siteMetadata } from '@/lib/metadata-defaults';
import { i18n, routeLocale } from '@/lib/i18n';

export const generateStaticParams = () => i18n.languages.map((lang) => ({ lang }));

interface Props { params: Promise<{ lang: string }> }

export async function generateMetadata({ params }: Props) {
  return siteMetadata(routeLocale((await params).lang));
}

export default async function Layout({ children, params }: Props & { children: React.ReactNode }) {
  return <SiteRoot locale={routeLocale((await params).lang)}>{children}</SiteRoot>;
}