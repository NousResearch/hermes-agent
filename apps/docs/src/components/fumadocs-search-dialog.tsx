import { useAlgoliaSearch, type AlgoliaOptions } from 'fumadocs-core/search/client';
import {
  SearchDialog, SearchDialogClose, SearchDialogContent, SearchDialogFooter,
  SearchDialogHeader, SearchDialogIcon, SearchDialogInput, SearchDialogList,
  SearchDialogOverlay, type SharedProps,
} from 'fumadocs-ui/components/dialog/search';

export default function FumadocsDialog({ searchOptions, ...props }: SharedProps & { searchOptions: AlgoliaOptions }) {
  const search = useAlgoliaSearch(searchOptions);
  const chinese = searchOptions.locale === 'zh-Hans';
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
