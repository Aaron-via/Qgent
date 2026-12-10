import { citationBadgeText, type ParsedCitation } from '../../lib/citations';
import { useAppStore } from '../../store/useAppStore';

/** A "[来源: ...]" citation. A citation naming a paper links to its PDF. */
export function CitationBadge({ cite }: { cite: ParsedCitation }) {
  const openPaper = useAppStore((state) => state.openPaper);
  const { label, title } = citationBadgeText(cite);
  const paperId = cite.paperId;
  const clickable = paperId != null;

  return (
    <span
      className="cite"
      data-paper={paperId ?? undefined}
      title={title}
      role={clickable ? 'button' : undefined}
      tabIndex={clickable ? 0 : undefined}
      onClick={paperId != null ? () => openPaper(paperId) : undefined}
      onKeyDown={
        paperId != null
          ? (event) => {
              if (event.key === 'Enter' || event.key === ' ') {
                event.preventDefault();
                openPaper(paperId);
              }
            }
          : undefined
      }
    >
      {label}
    </span>
  );
}
