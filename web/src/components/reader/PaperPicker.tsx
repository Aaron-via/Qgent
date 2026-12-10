import { useEffect, useMemo } from 'react';
import {
  EMPTY_MESSAGES,
  MULTI_KEY,
  useAppStore,
} from '../../store/useAppStore';

/**
 * In multi mode, the papers the newest answer cited. The server resolves these
 * against the papers table, so the ids and titles are real.
 */
export function PaperPicker() {
  const mode = useAppStore((state) => state.mode);
  const activeId = useAppStore((state) => state.activeId);
  const openPaper = useAppStore((state) => state.openPaper);
  const messages = useAppStore(
    (state) => state.threads[MULTI_KEY] ?? EMPTY_MESSAGES,
  );

  const cited = useMemo(() => {
    if (mode !== 'multi') return [];
    for (let index = messages.length - 1; index >= 0; index -= 1) {
      if (messages[index].role === 'assistant') {
        return messages[index].citations ?? [];
      }
    }
    return [];
  }, [mode, messages]);

  useEffect(() => {
    if (!cited.length) return;
    // A paper already open wins, so a new answer does not yank the PDF out
    // from under someone mid-sentence. Only an empty reader -- or one showing
    // a paper this answer never cited -- follows the answer.
    if (activeId != null && cited.some((paper) => paper.paper_id === activeId)) {
      return;
    }
    openPaper(cited[0].paper_id);
  }, [cited, activeId, openPaper]);

  if (!cited.length) {
    return (
      <span id="picker-wrap" style={{ display: 'none' }}>
        <select className="paper-select" aria-label="回答中引用的论文" />
      </span>
    );
  }

  const value = cited.some((paper) => paper.paper_id === activeId)
    ? String(activeId)
    : String(cited[0].paper_id);

  return (
    <span id="picker-wrap">
      <select
        className="paper-select"
        id="paper-select"
        aria-label="回答中引用的论文"
        value={value}
        onChange={(event) => openPaper(Number(event.target.value))}
      >
        {cited.map((paper, index) => (
          <option key={`${paper.paper_id}-${index}`} value={paper.paper_id}>
            《{paper.title}》
          </option>
        ))}
      </select>
    </span>
  );
}
