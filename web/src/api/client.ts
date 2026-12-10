import type {
  ChatReply,
  Paper,
  RepairStart,
  SessionInfo,
  SessionUser,
  Task,
  UploadStart,
  UsageInfo,
} from './types';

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
