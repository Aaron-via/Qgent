import { useRef, useState } from 'react';
import { useUpload } from '../../api/queries';

export function UploadDropzone() {
  const inputRef = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const upload = useUpload();

  const handleFiles = (files: FileList | null) => {
    if (files?.length) upload.mutate(Array.from(files));
  };

  return (
    <div
      className={over ? 'drop over' : 'drop'}
      id="drop"
      onClick={() => inputRef.current?.click()}
      onDragOver={(event) => {
        event.preventDefault();
        setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={(event) => {
        event.preventDefault();
        setOver(false);
        handleFiles(event.dataTransfer.files);
      }}
    >
      <svg
        width="22"
        height="22"
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
        aria-hidden="true"
      >
        <path d="M12 16V4m0 0L7.5 8.5M12 4l4.5 4.5" />
        <path d="M4 15v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3" />
      </svg>
      <div className="drop-title">拖入 PDF 或点击选择</div>
      <div className="drop-sub">自动解析 · 抽取 · 入库</div>
      <input
        ref={inputRef}
        type="file"
        id="file"
        accept="application/pdf,.pdf"
        multiple
        hidden
        // The input lives inside the dropzone, so its own click would bubble
        // back up and reopen the picker.
        onClick={(event) => event.stopPropagation()}
        onChange={(event) => {
          handleFiles(event.target.files);
          event.target.value = '';
        }}
      />
    </div>
  );
}
