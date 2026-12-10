/**
 * Locate a citation's page in the PDF text layer.
 *
 * The parsed tree does not keep page numbers, and the database only stores
 * section titles, so the page is found by searching what the PDF itself says.
 * A verbatim tool snippet is the strongest signal; the section title is the
 * fallback, skipping the table of contents that repeats every heading.
 */

export function normalisePage(text: string): string {
  return text.replace(/\s+/g, ' ').toLowerCase().trim();
}

/** A table-of-contents page repeats every heading; a body page does not. */
export function looksLikeContents(text: string): boolean {
  const headings = text.match(/\b\d+(?:\.\d+){1,2}\s+[a-z]/g);
  return (headings?.length ?? 0) >= 6;
}

export interface PageTextSource {
  numPages: number;
  text(page: number): Promise<string>;
}

export async function findPageInDoc(
  source: PageTextSource,
  sectionTitle: string,
  query = '',
  isCurrent: () => boolean = () => true,
): Promise<number | null> {
  const section = normalisePage(sectionTitle);
  const wanted = normalisePage(query);
  // Below ~24 characters a "snippet" is too generic to be evidence (it may be
  // a single common word), so only the section is searched.
  const needles =
    wanted.length >= 40
      ? [wanted.slice(0, 80), wanted.slice(0, 40)]
      : wanted.length >= 24
        ? [wanted.slice(0, 40)]
        : [];
  let contentsHit: number | null = null;

  for (let page = 1; page <= source.numPages; page += 1) {
    if (!isCurrent()) return null;
    const text = await source.text(page);
    if (needles.some((needle) => needle && text.includes(needle))) {
      return page;
    }
    if (section && text.includes(section)) {
      if (!looksLikeContents(text)) return page;
      contentsHit ??= page;
    }
  }
  // Only the contents page mentioned it: better than leaving the reader on
  // page 1, since the TOC entry at least points at the section.
  return contentsHit;
}