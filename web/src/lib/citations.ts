/** A parsed "[来源: ...]" citation from an answer. */
export interface ParsedCitation {
  section: string;
  /** One block ("4") or several ("0, 2"); null when the model cited a section. */
  block: string | null;
  paperId: number | null;
  paper: string | null;
}

/**
 * The system prompt asks for "[来源: Section: 5.4 Regularization, Block Index: 4]"
 * or, in multi mode, "[来源: 《Attention Is All You Need》, paper_id: 4, Section: 3.2]".
 * The paper and the id are taken out first, so what is left reads the same in
 * either mode -- the model also writes "Section 5.4" with no colon at all.
 */
export function parseCitation(inner: string): ParsedCitation {
  const raw = inner.trim().replace(/\s+/g, ' ');
  const idMatch = raw.match(/paper[_\s-]?id\s*[:=：]\s*(\d+)/i);
  const titleMatch = raw.match(/《([^》]+)》/);

  const stripped = raw
    .replace(/《[^》]*》/g, ' ')
    .replace(/paper[_\s-]?id\s*[:=：]\s*\d+/gi, ' ')
    .trim();

  // Models sometimes prefix the tool name: "execute_sql, Section: 3. Results".
  // Everything before the first Section marker is noise, so the citation
  // starts there instead of becoming a badge that reads like a query.
  const sectionAt = stripped.search(/Section\s*[:：]/i);
  const rest = (sectionAt >= 0 ? stripped.slice(sectionAt) : stripped)
    .replace(/^[\s,，]+/, '')
    .replace(/\s*[,，]\s*$/, '')
    .replace(/^Section\s*[:：]?\s*/i, '')
    .trim();

  const match = rest.match(
    /^(.*?)(?:\s*[,，]\s*Block\s*Index\s*[:：]?\s*(.+))?$/i,
  );

  return {
    section: match ? match[1].trim() || rest : rest,
    block: match && match[2] ? match[2].trim().replace(/\s*&\s*/g, ', ') : null,
    paperId: idMatch ? Number(idMatch[1]) : null,
    paper: titleMatch ? titleMatch[1].trim() : null,
  };
}

/** The badge text and tooltip, ported from the old citationBadge(). */
export function citationBadgeText(cite: ParsedCitation): {
  label: string;
  title: string;
} {
  const section = cite.section || '未知章节';
  const short = section.length > 26 ? `${section.slice(0, 25)}…` : section;

  const paper = cite.paper
    ? cite.paper.length > 30
      ? `${cite.paper.slice(0, 29)}…`
      : cite.paper
    : cite.paperId != null
      ? `paper ${cite.paperId}`
      : '';

  const label =
    (paper ? `${paper} · ` : '') +
    `§ ${short}` +
    (cite.block ? ` · B${cite.block}` : '');

  const title =
    (cite.paper ? `《${cite.paper}》` : '') +
    (cite.paperId != null ? ` (paper_id = ${cite.paperId})` : '') +
    (cite.paper || cite.paperId != null ? '\n' : '') +
    `来源：Section: ${section}` +
    (cite.block ? `, Block Index: ${cite.block}` : '') +
    (cite.paperId != null ? '\n点击在左侧打开这篇论文' : '');

  return { label, title };
}
