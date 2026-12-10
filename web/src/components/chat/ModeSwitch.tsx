import { useAppStore, type Mode } from '../../store/useAppStore';

const MODES: { value: Mode; label: string }[] = [
  { value: 'single', label: '单篇精读' },
  { value: 'multi', label: '多篇全局' },
];

export function ModeSwitch() {
  const mode = useAppStore((state) => state.mode);
  const setMode = useAppStore((state) => state.setMode);

  return (
    <div className="mode-switch" id="mode-switch" role="group" aria-label="问答范围">
      {MODES.map((item) => (
        <button
          key={item.value}
          className={mode === item.value ? 'mode-btn active' : 'mode-btn'}
          type="button"
          data-mode={item.value}
          onClick={() => setMode(item.value)}
        >
          {item.label}
        </button>
      ))}
    </div>
  );
}
