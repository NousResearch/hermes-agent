import defaultComponents from 'fumadocs-ui/mdx';
import type { MDXComponents } from 'mdx/types';
import { DefaultCalloutLabel } from '@/components/callout-label';
import { DocumentLink } from '@/components/document-link';
import { Mermaid } from '@/components/mermaid';
import { PublicImage } from '@/components/public-image';
import UserStoriesCollage from '@/components/UserStoriesCollage';
import AutomationBlueprintsCatalog from '@/components/AutomationBlueprintsCatalog';

export function getMDXComponents(components?: MDXComponents): MDXComponents {
  return {
    ...defaultComponents,
    a: DocumentLink,
    Link: DocumentLink,
    DefaultCalloutLabel,
    UserStoriesCollage,
    AutomationBlueprintsCatalog,
    img: PublicImage,
    PublicImage,
    Mermaid,
    ...components,
  };
}

export const useMDXComponents = getMDXComponents;
