import { useCallback, useRef, useState, type CSSProperties } from 'react';
import { ChatPane } from './components/chat/ChatPane';
import { Splitter } from './components/common/Splitter';
import { ReaderPane } from './components/reader/ReaderPane';
import type { PdfViewerHandle } from './components/reader/PdfViewer';
import { Sidebar } from './components/sidebar/Sidebar';

export default function App() {
  const [readerWidth, setReaderWidth] = useState<number | null>(null);
  const viewerRef = useRef<PdfViewerHandle>(null);

  const handleDrag = useCallback((width: number) => setReaderWidth(width), []);
  const handleEnd = useCallback(() => {
    // The reader's available width changed, so its PDF re-renders; keep the
    // page rather than dropping back to page 1.
    viewerRef.current?.reload();
  }, []);

  const readerStyle: CSSProperties | undefined =
    readerWidth == null ? undefined : { flex: `0 0 ${readerWidth}px` };

  return (
    <div className="app">
      <Sidebar />
      <main className="workspace">
        <ReaderPane style={readerStyle} viewerRef={viewerRef} />
        <Splitter onDrag={handleDrag} onEnd={handleEnd} />
        <ChatPane />
      </main>
    </div>
  );
}
