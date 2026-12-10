import { parseCitation } from './citations';

// The model writes ASCII or full-width colons depending on the language it
// continues in; both are the same citation to a reader.
const CITE_RE = /\[来源\s*[:：]\s*([^\]]+)\]/g;

/**
 * The model writes display math as \[...\] and inline math as \(...\), while
 * remark-math only understands dollar delimiters. Rewriting the two bracket
 * forms before parsing keeps the old renderer's behaviour.
 */
export function normaliseMath(text: string): string {
  return text
    .replace(/\\\[([\s\S]+?)\\\]/g, (_, body: string) => `$$${body}$$`)
    .replace(/\\\(([\s\S]+?)\\\)/g, (_, body: string) => `$${body}$`);
}

interface MdNode {
  type?: string;
  value?: string;
  url?: string;
  children?: MdNode[];
}

/**
 * Turn "[来源: ...]" into an mdast link whose URL carries the parsed citation.
 * A link node survives inside blockquotes and tables, where splitting the raw
 * string would break the surrounding Markdown. `Markdown.tsx` renders any link
 * with the `#qgcite=` prefix as a citation badge.
 */
export function remarkCitation() {
  return (tree: MdNode): void => {
    visit(tree);
  };
}

function visit(node: MdNode): void {
  if (!Array.isArray(node.children)) return;

  const next: MdNode[] = [];
  for (const child of node.children) {
    if (child.type === 'text' && typeof child.value === 'string') {
      const value = child.value;
      let last = 0;

      for (const match of value.matchAll(CITE_RE)) {
        const index = match.index ?? 0;
        if (index > last) {
          next.push({ type: 'text', value: value.slice(last, index) });
        }
        const parsed = parseCitation(match[1]);
        next.push({
          type: 'link',
          url: `#qgcite=${encodeURIComponent(JSON.stringify(parsed))}`,
          children: [{ type: 'text', value: match[0] }],
        });
        last = index + match[0].length;
      }

      if (last < value.length) {
        next.push({ type: 'text', value: value.slice(last) });
      }
    } else {
      visit(child);
      next.push(child);
    }
  }

  node.children = next;
}
