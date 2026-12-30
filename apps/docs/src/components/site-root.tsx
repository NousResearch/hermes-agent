import type { ReactNode } from 'react';
import Script from 'next/script';
import { defineTranslations } from 'fumadocs-core/i18n';
import { uiTranslations } from 'fumadocs-ui/i18n';
import { zhCN } from '@fumadocs/language/zh-cn';
import { SiteProvider } from './site-provider';
import { resolveGoogleTagManagerId } from '@/lib/gtm';
import { localizedHref, publicHref, type Locale } from '@/lib/urls';
import '@/styles/global.css';

const chineseUI = defineTranslations().extend(uiTranslations()).preset(zhCN()).get();

export function SiteRoot({ children, locale }: { children: ReactNode; locale: Locale }) {
  const gtmId = resolveGoogleTagManagerId(
    process.env.NEXT_PUBLIC_GOOGLE_TAG_MANAGER_ID,
    process.env.VERCEL_ENV,
  );
  return (
    <html lang={locale} suppressHydrationWarning>
      {/* OpenSearch autodiscovery (Chrome/Firefox "add search engine"); React
          hoists this into <head> alongside the Next metadata. */}
      <link
        rel="search"
        type="application/opensearchdescription+xml"
        title="Hermes Agent"
        href={publicHref(localizedHref('/opensearch.xml', locale))}
      />
      <body className="flex min-h-screen flex-col">
        {gtmId ? (
          <>
            <Script id="gtm-init" strategy="afterInteractive">
              {`(function(w,d,s,l,i){w[l]=w[l]||[];w[l].push({'gtm.start':new Date().getTime(),event:'gtm.js'});var f=d.getElementsByTagName(s)[0],j=d.createElement(s),dl=l!='dataLayer'?'&l='+l:'';j.async=true;j.src='https://www.googletagmanager.com/gtm.js?id='+i+dl;f.parentNode.insertBefore(j,f);})(window,document,'script','dataLayer',${JSON.stringify(gtmId)});`}
            </Script>
            <noscript>
              <iframe
                src={`https://www.googletagmanager.com/ns.html?id=${encodeURIComponent(gtmId)}`}
                height="0"
                width="0"
                style={{ display: 'none', visibility: 'hidden' }}
                title="Google Tag Manager"
              />
            </noscript>
          </>
        ) : null}
        <SiteProvider locale={locale} translations={locale === 'zh-Hans' ? chineseUI : undefined}>{children}</SiteProvider>
      </body>
    </html>
  );
}
