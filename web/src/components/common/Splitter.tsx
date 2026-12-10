import { useCallback, useEffect, useRef, useState } from 'react';

const MIN_READER = 340;
const MIN_CHAT = 380;

interface Props {
  onDrag: (width: number) => void;
  /** Called once on release; the reader re-renders its PDF at the new width. */
  onEnd: () => void;
}

export function Splitter({ onDrag, onEnd }: Props) {
  const ref = useRef<HTMLDivElement>(null);
  const dragging = useRef(false);
  const [active, setActive] = useState(false);

  const finish = useCallback(() => {
    if (!dragging.current) return;
    dragging.current = false;
    setActive(false);
    document.body.style.cursor = '';
    document.body.style.userSelect = '';
    onEnd();
  }, [onEnd]);

  useEffect(() => {
    const onMove = (event: MouseEvent) => {
      if (!dragging.current) return;
      const workspace = ref.current?.parentElement?.getBoundingClientRect();
      if (!workspace) return;
      const width = Math.min(
        Math.max(MIN_READER, event.clientX - workspace.left),
        workspace.width - MIN_CHAT,
      );
      onDrag(width);
    };

    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', finish);
    return () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', finish);
    };
  }, [onDrag, finish]);

  return (
    <div
      ref={ref}
      className={active ? 'splitter dragging' : 'splitter'}
      title="拖动调整宽度"
      onMouseDown={(event) => {
        event.preventDefault();
        dragging.current = true;
        setActive(true);
        document.body.style.cursor = 'col-resize';
        document.body.style.userSelect = 'none';
      }}
    />
  );
}
