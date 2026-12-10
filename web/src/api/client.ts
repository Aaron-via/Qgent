import type {
  ChatReply,
  ChatStreamHandlers,
  Paper,
  RepairStart,
  SessionInfo,
  SessionUser,
  Task,
  UploadStart,
  UsageInfo,
} from './types';

interface StreamEvent {
  type:
    | 'start'
    | 'step'
    | 'delta'
    | 'tool'
    | 'tool_result'
    | 'final'
    | 'error';
  text?: string;
  step?: number;
  max_steps?: number;
  name?: string;
  arguments?: string;
  preview?: string;
  reply?: string;
  citations?: ChatReply['citations'];
  sources?: ChatReply['sources'];
  detail?: string;
  status?: number;
}

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
    this.name = 'ApiError';
  }
}

/**
 * FastAPI answers an application error with `detail` as a string, but a
 * request-validation failure (422) with `detail` as a list of objects. Passing
 * that to `new Error()` used to render "[object Object]", so both shapes are
 * spelled out here.
 */
export function describeError(body: unknown, status: number): string {
  const detail =
    body && typeof body === 'object' && 'detail' in body
      ? (body as { detail: unknown }).detail
      : null;

  if (typeof detail === 'string' && detail) return detail;

  if (Array.isArray(detail)) {
    const parts = detail.map((item) => {
      if (item && typeof item === 'object') {
        const record = item as { loc?: unknown; msg?: unknown };
        const where = Array.isArray(record.loc) ? record.loc.join('.') : '';
        const what = record.msg || JSON.stringify(item);
        return where ? `${where}: ${what}` : String(what);
      }
      return String(item);
    });
    return `HTTP ${status} 请求格式不符：${parts.join('；') || '服务端未说明原因'}` +
      '（若刚更新过后端代码，请重启服务）';
  }

  if (detail != null) {
    return typeof detail === 'object' ? JSON.stringify(detail) : String(detail);
  }

  return `HTTP ${status}`;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, { credentials: 'same-origin', ...init });
  if (!response.ok) {
    let body: unknown = null;
    try {
      body = await response.json();
    } catch {
      // Not JSON: the status line is all there is.
    }
    throw new ApiError(describeError(body, response.status), response.status);
  }
  return (await response.json()) as T;
}

export const api = {
  papers: () => request<Paper[]>('/api/papers'),

  upload: (file: File) => {
    const body = new FormData();
    body.append('file', file);
    return request<UploadStart>('/api/upload', { method: 'POST', body });
  },

  task: (taskId: string) => request<Task>(`/api/status/${taskId}`),

  activeTasks: () => request<Task[]>('/api/tasks/active'),

  cancelTask: (taskId: string) =>
    request<{ cancelled?: boolean; cancelling?: boolean }>(
      `/api/tasks/${taskId}/cancel`,
      { method: 'POST' },
    ),

  chat: (paperId: number | null, message: string) =>
    request<ChatReply>('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ paper_id: paperId, message }),
    }),

  /**
   * Same answer as `chat`, but progress and tokens arrive as SSE events.
   * `final` is authoritative; the streamed text is only a preview.
   */
  chatStream: async (
    paperId: number | null,
    message: string,
    handlers: ChatStreamHandlers,
  ): Promise<ChatReply> => {
    const response = await fetch('/api/chat/stream', {
      method: 'POST',
      credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ paper_id: paperId, message }),
    });
    if (!response.ok) {
      let body: unknown = null;
      try {
        body = await response.json();
      } catch {
        // Not JSON: the status line is all there is.
      }
      throw new ApiError(
        describeError(body, response.status),
        response.status,
      );
    }
    if (!response.body) {
      throw new ApiError('浏览器不支持流式响应', 0);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    const state: { reply: ChatReply | null; error: ApiError | null } = {
      reply: null,
      error: null,
    };
    let buffer = '';

    const dispatch = (event: StreamEvent) => {
      switch (event.type) {
        case 'start':
          handlers.onStart?.();
          break;
        case 'step':
          handlers.onStep?.(event.step ?? 0, event.max_steps ?? 0);
          break;
        case 'delta':
          if (event.text) handlers.onDelta?.(event.text);
          break;
        case 'tool':
          handlers.onTool?.({
            name: event.name ?? '',
            arguments: event.arguments ?? '',
          });
          break;
        case 'tool_result':
          handlers.onToolResult?.({
            name: event.name ?? '',
            preview: event.preview ?? '',
          });
          break;
        case 'final':
          state.reply = {
            reply: event.reply ?? '',
            citations: event.citations ?? [],
            ...(event.sources ? { sources: event.sources } : {}),
          };
          break;
        case 'error':
          state.error = new ApiError(
            event.detail ?? '问答失败',
            event.status ?? 500,
          );
          break;
      }
    };

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let boundary = buffer.indexOf('\n\n');
      while (boundary >= 0) {
        const block = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        for (const line of block.split('\n')) {
          if (!line.startsWith('data: ')) continue;
          let event: StreamEvent;
          try {
            event = JSON.parse(line.slice(6)) as StreamEvent;
          } catch {
            continue;
          }
          dispatch(event);
          if (state.error) {
            await reader.cancel().catch(() => undefined);
            throw state.error;
          }
        }
        boundary = buffer.indexOf('\n\n');
      }
    }

    if (state.reply) return state.reply;
    throw new ApiError('流式响应提前结束', 0);
  },

  repair: (paperId: number) =>
    request<RepairStart>(`/api/repair/${paperId}`, { method: 'POST' }),

  pdfUrl: (paperId: number) => `/api/pdf/${paperId}`,

  session: () => request<SessionInfo>('/api/session'),

  usage: () => request<UsageInfo>('/api/usage'),

  login: (password: string, email?: string) =>
    request<{ ok: boolean; required: boolean; user?: SessionUser }>(
      '/api/login',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ password, email }),
      },
    ),

  register: (email: string, password: string, inviteCode: string) =>
    request<{ ok: boolean; required: boolean; user?: SessionUser }>(
      '/api/register',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          email,
          password,
          invite_code: inviteCode,
        }),
      },
    ),

  logout: () => request<{ ok: boolean }>('/api/logout', { method: 'POST' }),
};
