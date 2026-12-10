import ReactMarkdown, { type Components } from 'react-markdown';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import { normaliseMath, remarkCitation } from '../../lib/markdown';
import type { ParsedCitation } from '../../lib/citations';
import { CitationBadge } from './CitationBadge';

const CITE_PREFIX = '#qgcite=';

const components: Components = {
  a({ href, children }) {
    if (href?.startsWith(CITE_PREFIX)) {
      try {
        const parsed = JSON.parse(
          decodeURIComponent(href.slice(CITE_PREFIX.length)),
        ) as ParsedCitation;
        return <CitationBadge cite={parsed} />;
      } catch {
        return <span>{children}</span>;
      }
    }
    // react-markdown applies its URL sanitiser before this runs, so a model
    // that writes a javascript: link has already had it neutralised.
    return <a href={href}>{children}</a>;
  },
  table({ children }) {
    // Wide result tables get their own scroll container.
    return (
      <div className="table-wrap">
        <table>{children}</table>
      </div>
    );
  },
};

export function Markdown({ text }: { text: string }) {
  return (
    <ReactMarkdown
      remarkPlugins={[remarkGfm, remarkMath, remarkCitation]}
      rehypePlugins={[[rehypeKatex, { throwOnError: false }]]}
      components={components}
    >
      {normaliseMath(text)}
    </ReactMarkdown>
  );
}
