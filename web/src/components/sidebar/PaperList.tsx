import type { Paper } from '../../api/types';

interface Props {
  papers: Paper[];
  activeId: number | null;
  onOpen: (paperId: number) => void;
  onRepair: (paperId: number) => void;
}

export function PaperList({ papers, activeId, onOpen, onRepair }: Props) {
  return (
    <div className="paper-list" id="papers">
      {papers.map((paper) => (
        <button
          key={paper.id}
          className={paper.id === activeId ? 'paper active' : 'paper'}
          data-id={paper.id}
          title={paper.title}
          onClick={() => onOpen(paper.id)}
        >
          <div className="paper-title">{paper.title}</div>
          <div className="paper-meta">
            {paper.domain ? <span className="domain">{paper.domain}</span> : null}
            {paper.missing ? (
              <span
                className="badge-partial"
                data-repair={paper.id}
                title={`上次抽取有 ${paper.missing} 个单元没入库；点这里重新抽取这些单元`}
                onClick={(event) => {
                  // The badge sits inside the paper button: this click means
                  // "repair", not "open".
                  event.stopPropagation();
                  onRepair(paper.id);
                }}
              >
                缺 {paper.missing} 项 · 补全
              </span>
            ) : null}
          </div>
        </button>
      ))}
    </div>
  );
}
