import { afterEach, describe, expect, it, vi } from 'vitest';
import { api, ApiError } from './client';

const encoder = new TextEncoder();

/**
 * A stand-in for the SSE response `/api/chat/stream` returns. Chunks are
 * enqueued verbatim so a test can split an event wherever it likes -- the
 * parser must not assume one `read()` equals one event.
 */
function sseResponse(chunks: string[]): Response {
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(encoder.encode(chunk));
      controller.close();
    },
  });
  return new Response(body, {
    status: 200,
    headers: { 'Content-Type': 'text/event-stream' },
  });
}

function errorResponse(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('api.chatStream', () => {
  it('parses events split across arbitrary read boundaries', async () => {
    const events = [
      'data: {"type":"start"}\n\n',
      'data: {"type":"step","step":1,"max_steps":8}\n\n',
      'data: {"type":"delta","step":1,"text":"BLEU "}\n\n',
      'data: {"type":"tool","name":"execute_sql","arguments":"SELECT 1"}\n\n',
      'data: {"type":"delta","step":2,"text":"是 28.4。"}\n\n',
      'data: {"type":"final","reply":"BLEU 是 28.4。","citations":[{"paper_id":4,"title":"Attention Is All You Need"}],"sources":[{"paper_id":4,"title":"Attention Is All You Need","evidence_path":"Section: 5.4 Regularization, Block Index: 1","snippet":"BLEU 28.4","tool":"execute_sql"}]}\n\n',
    ].join('');
    // One-character chunks: every boundary in the stream gets crossed.
    const chunks = [...events];
    const fetchMock = vi.fn().mockResolvedValue(sseResponse(chunks));
    vi.stubGlobal('fetch', fetchMock);

    const deltas: string[] = [];
    const tools: string[] = [];
    const steps: Array<[number, number]> = [];
    const starts: number[] = [];

    const reply = await api.chatStream(4, 'BLEU 是多少？', {
      onStart: () => starts.push(1),
      onStep: (step, max) => steps.push([step, max]),
      onDelta: (text) => deltas.push(text),
      onTool: (tool) => tools.push(tool.name),
    });

    expect(starts).toHaveLength(1);
    expect(steps).toEqual([[1, 8]]);
    expect(tools).toEqual(['execute_sql']);
    expect(deltas).toEqual(['BLEU ', '是 28.4。']);
    // `final` is authoritative, not the concatenation of deltas.
    expect(reply).toEqual({
      reply: 'BLEU 是 28.4。',
      citations: [{ paper_id: 4, title: 'Attention Is All You Need' }],
      sources: [
        {
          paper_id: 4,
          title: 'Attention Is All You Need',
          evidence_path: 'Section: 5.4 Regularization, Block Index: 1',
          snippet: 'BLEU 28.4',
          tool: 'execute_sql',
        },
      ],
    });

    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe('/api/chat/stream');
    expect(JSON.parse(init.body)).toEqual({
      paper_id: 4,
      message: 'BLEU 是多少？',
    });
  });

  it('ignores keep-alive comments and non-data lines', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        sseResponse([
          ': ping\n\n',
          'event: message\n',
          'data: {"type":"delta","text":"ok"}\n\n',
          'data: {not json}\n\n',
          'data: {"type":"final","reply":"ok","citations":[]}\n\n',
        ]),
      ),
    );

    const deltas: string[] = [];
    const reply = await api.chatStream(null, 'hi', {
      onDelta: (text) => deltas.push(text),
    });

    expect(deltas).toEqual(['ok']);
    expect(reply.reply).toBe('ok');
  });

  it('throws the streamed error event with its status', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        sseResponse([
          'data: {"type":"step","step":1,"max_steps":8}\n\n',
          'data: {"type":"error","detail":"LLM 调用超时","status":504}\n\n',
        ]),
      ),
    );

    await expect(
      api.chatStream(4, 'hi', {}),
    ).rejects.toMatchObject({ name: 'ApiError', message: 'LLM 调用超时', status: 504 });
  });

  it('rejects a stream that ends without a final event', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        sseResponse(['data: {"type":"delta","text":"半句"}\n\n']),
      ),
    );

    const error = await api.chatStream(4, 'hi', {}).catch((caught) => caught);
    expect(error).toBeInstanceOf(ApiError);
    expect(error.message).toBe('流式响应提前结束');
    expect(error.status).toBe(0);
  });

  it('maps a pre-stream HTTP error through describeError', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(errorResponse(409, { detail: '论文未解析完成' })),
    );

    await expect(api.chatStream(4, 'hi', {})).rejects.toMatchObject({
      message: '论文未解析完成',
      status: 409,
    });
  });

  it('reports a missing response body instead of hanging', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(new Response(null, { status: 200 })),
    );

    await expect(api.chatStream(4, 'hi', {})).rejects.toThrow(
      '浏览器不支持流式响应',
    );
  });
});