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
  const tag = locale === 'zh-Hans' || locale === 'tr' ? locale : 'en';
  const search = useAlgoliaSearch({ ...fumadocsSearch.options, tag });
  const errorText = tag === 'zh-Hans'
    ? '搜索失败，请检查网络连接后重试。'
    : tag === 'tr' ? 'Arama başarısız oldu. Bağlantınızı denetleyip yeniden deneyin.' : 'Search failed. Check your connection and try again.';
  const providerText = tag === 'zh-Hans'
    ? '搜索服务由 Algolia 提供'
    : tag === 'tr' ? 'Arama hizmeti Algolia tarafından sağlanır' : 'Search powered by Algolia';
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
            {errorText}
          </p>
        ) : <SearchDialogList />}
        <SearchDialogFooter className="text-end text-xs text-fd-muted-foreground">
          <a href="https://www.algolia.com/" rel="noreferrer noopener">
            {providerText}
          </a>
        </SearchDialogFooter>
      </SearchDialogContent>
    </SearchDialog>
  );
}
