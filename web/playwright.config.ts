import { defineConfig } from '@playwright/test';

const BASE_URL = 'http://127.0.0.1:8010';

// Playwright launches the command through the platform shell, and cmd.exe
// rejects a forward-slash path to an executable.
const PYTHON =
  process.platform === 'win32'
    ? '.venv\\Scripts\\python.exe'
    : '.venv/bin/python';

// Uses the Chrome already installed on the machine (no browser download). The
// tests only exercise read paths -- selecting a paper, rendering its PDF and
// switching scope -- so running them never spends model calls.
export default defineConfig({
  testDir: './e2e',
  timeout: 60_000,
  fullyParallel: false,
  workers: 1,
  use: {
    baseURL: BASE_URL,
    channel: 'chrome',
    viewport: { width: 1600, height: 1000 },
    trace: 'retain-on-failure',
  },
  webServer: {
    command: `${PYTHON} main.py`,
    cwd: '..',
    url: BASE_URL,
    reuseExistingServer: true,
    timeout: 120_000,
    env: { PORT: '8010' },
  },
});
