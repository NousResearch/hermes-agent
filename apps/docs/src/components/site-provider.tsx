"use client";

import { lazy, type ReactNode } from 'react';
import { usePathname, useRouter } from 'next/navigation';
import { RootProvider } from 'fumadocs-ui/provider/next';
import { localizedHref, toLocale, type Locale } from '@/lib/urls';

const SearchDialog = lazy(() => import('./fumadocs-search-dialog'));

export function SiteProvider({ children, locale, translations }: { children: ReactNode; locale: Locale; translations?: Record<string, string> }) {
  const pathname = usePathname();
  const router = useRouter();
  return (
    <RootProvider
      theme={{ defaultTheme: 'dark', enableSystem: true }}
      search={{ SearchDialog, preload: false }}
      i18n={{
        locale,
        translations,
        defaultLanguage: 'en',
        hideLocale: 'default-locale',
        locales: [{ locale: 'en', name: 'English' }, { locale: 'zh-Hans', name: '简体中文' }, { locale: 'ja', name: '日本語' }],
        onLocaleChange: (next) => router.push(localizedHref(pathname + window.location.search + window.location.hash, toLocale(next))),
      }}
    >
      {children}
    </RootProvider>
  );
}
