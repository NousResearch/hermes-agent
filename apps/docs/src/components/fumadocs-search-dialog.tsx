import { useI18n } from 'fumadocs-ui/contexts/i18n';
import { fumadocsSearch } from '@/lib/search-client';
import { useAlgoliaSearch } from 'fumadocs-core/search/client';
import {
  SearchDialog, SearchDialogClose, SearchDialogContent, SearchDialogFooter,
  SearchDialogHeader, SearchDialogIcon, SearchDialogInput, SearchDialogList,
  SearchDialogOverlay, type SharedProps,
} from 'fumadocs-ui/components/dialog/search';

export default function FumadocsDialog(props: SharedProps) {
  const { locale } = useI18n();
  const chinese = locale === 'zh-Hans';
  const search = useAlgoliaSearch({ ...fumadocsSearch.options, tag: chinese ? 'zh-Hans' : 'en' });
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
            {chinese ? '搜索失败，请检查网络连接后重试。' : 'Search failed. Check your connection and try again.'}
          </p>
        ) : <SearchDialogList />}
        <SearchDialogFooter className="text-end text-xs text-fd-muted-foreground">
          <a href="https://www.algolia.com/" rel="noreferrer noopener">
            {chinese ? '搜索服务由 Algolia 提供' : 'Search powered by Algolia'}
          </a>
        </SearchDialogFooter>
      </SearchDialogContent>
    </SearchDialog>
  );
}
