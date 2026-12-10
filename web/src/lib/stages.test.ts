import { describe, expect, it } from 'vitest';
import { STAGES, stepStates } from './stages';

describe('stepStates', () => {
  it('shows parsing while MinerU runs', () => {
    expect(stepStates('parsing')).toEqual({ parse: 'active', extract: '' });
  });

  it('shows extraction after parsing succeeds', () => {
    expect(stepStates('extracting')).toEqual({ parse: 'done', extract: 'active' });
    expect(stepStates('repairing')).toEqual({ parse: 'done', extract: 'active' });
  });

  it('marks a partial import as a warning, not a failure', () => {
    expect(stepStates('partial')).toEqual({ parse: 'done', extract: 'warn' });
    expect(STAGES.partial[1]).toBe('warn');
  });

  it('marks the whole run failed without claiming which stage died', () => {
    expect(stepStates('failed')).toEqual({ parse: 'done', extract: 'failed' });
  });
});
