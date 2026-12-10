import type { TaskStage } from '../api/types';

export type StageKind = 'pending' | 'active' | 'done' | 'warn' | 'failed';

/** Labels and colours for one ingest/repair card. */
export const STAGES: Record<TaskStage, readonly [string, StageKind]> = {
  queued: ['排队中…', 'pending'],
  parsing: ['MinerU 解析 PDF…', 'active'],
  extracting: ['抽取实验 / 声明 / 正文并入库…', 'active'],
  repairing: ['重新抽取未入库的单元…', 'active'],
  done: ['解析与入库完成', 'done'],
  partial: ['已入库，但有单元未能抽取', 'warn'],
  failed: ['处理失败', 'failed'],
};

export const KIND_CLASS: Record<StageKind, string> = {
  pending: '',
  active: '',
  done: ' done',
  warn: ' warn',
  failed: ' failed',
};

export type StepStatus = '' | 'active' | 'done' | 'failed' | 'warn';

export interface StepStates {
  parse: StepStatus;
  extract: StepStatus;
}

/**
 * The two step dots on a task card. `failed` carries no information about
 * which stage died -- main.py sets it from either child process -- so the card
 * shows the post-parse step as the failed one, as the old `paint()` did.
 */
export function stepStates(stage: TaskStage): StepStates {
  switch (stage) {
    case 'parsing':
      return { parse: 'active', extract: '' };
    case 'extracting':
    case 'repairing':
      return { parse: 'done', extract: 'active' };
    case 'done':
      return { parse: 'done', extract: 'done' };
    case 'partial':
      return { parse: 'done', extract: 'warn' };
    case 'failed':
      return { parse: 'done', extract: 'failed' };
    case 'queued':
    default:
      return { parse: '', extract: '' };
  }
}
