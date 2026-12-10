import { useEffect, useRef } from 'react';

interface Props {
  current: number;
  total: number;
  onGo: (page: number) => void;
}

export function PageNav({ current, total, onGo }: Props) {
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    // Never overwrite what the reader is typing.
    const input = inputRef.current;
    if (input && document.activeElement !== input) {
      input.value = String(current);
    }
  }, [current]);

  const commit = () => {
    const input = inputRef.current;
    if (!input) return;
    const number = Math.min(
      Math.max(1, parseInt(input.value, 10) || 1),
      total || 1,
    );
    input.value = String(number);
    onGo(number);
  };

  if (!total) {
    return <span className="pane-note" id="reader-page" style={{ display: 'none' }} />;
  }

  return (
    <span className="pane-note" id="reader-page">
      第{' '}
      <input
        ref={inputRef}
        className="page-input"
        id="page-input"
        type="number"
        min={1}
        max={total}
        defaultValue={1}
        aria-label="跳转到页码"
        onBlur={commit}
        onKeyDown={(event) => {
          if (event.key === 'Enter') commit();
        }}
      />{' '}
      / <span id="page-total">{total}</span> 页
    </span>
  );
}
