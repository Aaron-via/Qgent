import { existsSync } from 'node:fs';
import { defineConfig } from '@playwright/test';

const BASE_URL = 'http://127.0.0.1:8010';

// Playwright launches the command through the platform shell, and cmd.exe
// rejects a forward-slash path to an executable. CI runs without a venv, so
// PYTHON=python is set there.
const VENV =
  process.platform === 'win32'
    ? '.venv\\Scripts\\python.exe'
    : '.venv/bin/python';
const PYTHON = process.env.PYTHON ?? (existsSync(VENV) ? VENV : 'python');

// Locally the suite uses the installed Chrome (no browser download). CI sets
// PLAYWRIGHT_CHANNEL=chromium and installs Playwright's own build.
const CHANNEL = (process.env.PLAYWRIGHT_CHANNEL ?? 'chrome') as
  | 'chrome'
  | 'chromium';

const env: Record<string, string> = {};
for (const [key, value] of Object.entries(process.env)) {
  if (value !== undefined) env[key] = value;
}
// The server listens on its own port so a dev instance on 8000 is untouched;
// PORT is overridden last so the caller cannot accidentally clash with it.
env.PORT = '8010';
// The specs drive the single-user shell and never log in; a developer's
// MULTI_TENANT=1 .env would otherwise show the auth card. Environment
// variables win over .env in pydantic-settings.
env.MULTI_TENANT = '0';
env.EMBED_WORKER = '0';

// The tests only exercise read paths -- selecting a paper, rendering its PDF
// and switching scope -- so running them never spends model calls. The chat
// test stubs /api/chat.
export default defineConfig({
  testDir: './e2e',
  timeout: 60_000,
  fullyParallel: false,
  workers: 1,
  use: {
    baseURL: BASE_URL,
    channel: CHANNEL,
    viewport: { width: 1600, height: 1000 },
    trace: 'retain-on-failure',
  },
  webServer: {
    command: `${PYTHON} main.py`,
    cwd: '..',
    url: BASE_URL,
    reuseExistingServer: true,
    timeout: 120_000,
    env,
  },
});