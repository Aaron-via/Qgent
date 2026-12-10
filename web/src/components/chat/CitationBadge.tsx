import { citationBadgeText, type ParsedCitation } from '../../lib/citations';
import { useAppStore } from '../../store/useAppStore';

/**
 * A "[来源: ...]" citation. Clicking opens the paper and asks the reader to
 * scroll to the section (or, when a tool snippet is available, the page that
 * contains it). A single-paper session has no paper_id in its citations, so
 * the active paper stands in; in multi mode an unattributed citation is not
 * clickable rather than jumping to whichever paper happens to be open.
 */
export function CitationBadge({
  cite,
  query,
}: {
  cite: ParsedCitation;
  query?: string;
}) {
  const openPaper = useAppStore((state) => state.openPaper);
  const setCitationTarget = useAppStore((state) => state.setCitationTarget);
  const activeId = useAppStore((state) => state.activeId);
  const mode = useAppStore((state) => state.mode);
  const { label, title } = citationBadgeText(cite);
  const paperId =
    cite.paperId ?? (mode === 'single' ? (activeId ?? null) : null);
  const clickable = paperId != null;

  const jump = () => {
    if (paperId == null) return;
    openPaper(paperId);
    setCitationTarget({
      paperId,
      section: cite.section,
      block: cite.block,
      query,
      nonce: Date.now(),
    });
  };

  return (
    <span
      className="cite"
      data-paper={paperId ?? undefined}
      title={title}
      role={clickable ? 'button' : undefined}
      tabIndex={clickable ? 0 : undefined}
      onClick={clickable ? jump : undefined}
      onKeyDown={
        clickable
          ? (event) => {
              if (event.key === 'Enter' || event.key === ' ') {
                event.preventDefault();
                jump();
              }
            }
          : undefined
      }
    >
      {label}
    </span>
  );
}
