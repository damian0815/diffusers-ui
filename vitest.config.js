import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    environment: 'jsdom',
    setupFiles: ['frontend/test-setup.js'],
    include: ['frontend/**/*.test.js'],
    // RAM: the default pool spawns one jsdom worker per core (~GB for this
    // repo's small, fast files). fileParallelism: false keeps fresh per-file
    // isolation but runs files one at a time in a single worker; the threads
    // pool also avoids the fork teardown that EPERMs in sandboxes.
    pool: 'threads',
    fileParallelism: false,
  },
});
