// The shapes main.py returns. Kept in one place so a backend rename fails the
// type check here instead of rendering "[object Object]" at runtime.

export type TaskStage =
  | 'queued'
  | 'parsing'
  | 'extracting'
  | 'repairing'
  | 'done'
  | 'partial'
  | 'failed';

export type TaskStatus = 'processing' | 'done' | 'failed';

export interface Task {
  task_id: string;
  kind: 'ingest' | 'repair';
  status: TaskStatus;
  stage: TaskStage;
  filename: string;
  message: string;
  log: string[];
  error: string | null;
  paper_id: number | null;
  title: string | null;
}

export interface Paper {
  id: number;
  title: string;
  domain: string;
  created_at: string | null;
  status: string;
  /** Units the last extraction run could not store; 0 means none were reported. */
  missing: number;
}

export interface Citation {
  paper_id: number;
  title: string;
}

export interface ChatReply {
  reply: string;
  citations: Citation[];
  /** Evidence paths the tools actually returned for this question. */
  sources?: SourceRef[];
}

export interface SourceRef {
  paper_id: number | null;
  title: string | null;
  /** "Section: 4.1 Classification Accuracy, Block Index: 1" as stored. */
  evidence_path: string;
  snippet: string;
  tool: string;
  /** True when `snippet` is verbatim text that can be searched in the PDF. */
  from_content?: boolean;
}

export interface StreamTool {
  name: string;
  arguments: string;
}

export interface ChatStreamHandlers {
  onStart?: () => void;
  onStep?: (step: number, maxSteps: number) => void;
  onDelta?: (text: string) => void;
  onTool?: (tool: StreamTool) => void;
  onToolResult?: (result: { name: string; preview: string }) => void;
}

export interface UploadStart {
  task_id: string;
  filename: string;
}

export interface RepairStart extends UploadStart {
  deduplicated?: boolean;
}

export interface SessionUser {
  id: number;
  email: string;
}

export interface UsageInfo {
  tokens: number;
  cost: number;
  calls: number;
  limit: number;
}

export interface SessionInfo {
  mode: 'password' | 'user';
  required: boolean;
  authenticated: boolean;
  user?: SessionUser | null;
  /** True when the deployment accepts invite-code sign-ups. */
  registration?: boolean;
}
