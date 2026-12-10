import { useEffect, useRef, useState } from 'react';
import type { Mode } from '../../store/useAppStore';

interface Props {
  threadKey: string | null;
  mode: Mode;
  pending: boolean;
  onSend: (text: string) => void;
}

export function Composer({ threadKey, mode, pending, onSend }: Props) {
  const [value, setValue] = useState('');
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  const busy = threadKey == null || pending;
  const disabled = busy || !value.trim();

  useEffect(() => {
    const element = textareaRef.current;
    if (!element) return;
    element.style.height = 'auto';
    element.style.height = `${Math.min(168, element.scrollHeight)}px`;
  }, [value]);

  const submit = () => {
    if (disabled) return;
    const text = value;
    setValue('');
    onSend(text);
  };

  const placeholder =
    threadKey == null
      ? '先在左侧选择一篇论文'
      : pending
        ? '正在回答，请稍候…'
        : mode === 'multi'
          ? '跨库提问，例如：这几篇论文在 BLEU 上谁更高？'
          : '就这篇论文提问，例如：主实验在哪些数据集上做了对比？';

  return (
    <div className="composer-wrap">
      <div className="composer">
        <textarea
          ref={textareaRef}
          id="input"
          rows={1}
          placeholder={placeholder}
          value={value}
          onChange={(event) => setValue(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === 'Enter' && !event.shiftKey) {
              event.preventDefault();
              submit();
            }
          }}
        />
        <div className="composer-foot">
          <span className="composer-hint">Enter 发送 · Shift + Enter 换行</span>
          <button
            className="send"
            id="send"
            type="button"
            aria-label="发送"
            disabled={disabled}
            onClick={submit}
          >
            <svg
              width="18"
              height="18"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2.25"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <path d="M12 19V5m0 0-6 6m6-6 6 6" />
            </svg>
          </button>
        </div>
      </div>
    </div>
  );
}
