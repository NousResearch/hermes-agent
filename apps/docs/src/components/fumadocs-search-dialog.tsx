import { useI18n } from 'fumadocs-ui/contexts/i18n';
import { fumadocsSearch } from '@/lib/search-client';
import { toLocale, type Locale } from '@/lib/urls';
import { useAlgoliaSearch } from 'fumadocs-core/search/client';
import {
  SearchDialog, SearchDialogClose, SearchDialogContent, SearchDialogFooter,
  SearchDialogHeader, SearchDialogIcon, SearchDialogInput, SearchDialogList,
  SearchDialogOverlay, type SharedProps,
} from 'fumadocs-ui/components/dialog/search';

const COPY: Record<Locale, { error: string; credit: string }> = {
  en: { error: 'Search failed. Check your connection and try again.', credit: 'Search powered by Algolia' },
  'zh-Hans': { error: '搜索失败，请检查网络连接后重试。', credit: '搜索服务由 Algolia 提供' },
  ja: { error: '検索に失敗しました。接続を確認してもう一度お試しください。', credit: '検索は Algolia が提供しています' },
};

export default function FumadocsDialog(props: SharedProps) {
  const locale = toLocale(useI18n().locale);
  const copy = COPY[locale];
  const search = useAlgoliaSearch({ ...fumadocsSearch.options, tag: locale });
  return (
    <SearchDialog {...props} {...search}>
      <SearchDialogOverlay />
      <SearchDialogContent>
        <SearchDialogHeader>
          <SearchDialogIcon />
          <SearchDialogInput />
          <SearchDialogClose />
        </SearchDialogHeader>
        {search.error ? (
          <p role="alert" className="p-4 text-sm text-fd-error">
            {copy.error}
          </p>
        ) : <SearchDialogList />}
        <SearchDialogFooter className="text-end text-xs text-fd-muted-foreground">
          <a href="https://www.algolia.com/" rel="noreferrer noopener">
            {copy.credit}
          </a>
        </SearchDialogFooter>
      </SearchDialogContent>
    </SearchDialog>
  );
}
