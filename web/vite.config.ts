import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { viteStaticCopy } from 'vite-plugin-static-copy';

// The FastAPI server owns /api. In development Vite proxies it so the app runs
// on 5173 with hot reload and never needs CORS; in production the built assets
// are served by FastAPI itself (see main.py) and the same relative URLs work.
export default defineConfig({
  plugins: [
    react(),
    // PDF.js needs its cMap and standard-font data at runtime. Copying them
    // out of node_modules keeps the reader working offline instead of pointing
    // at a CDN the way the old single-file frontend did.
    viteStaticCopy({
      targets: [
        { src: 'node_modules/pdfjs-dist/cmaps', dest: 'pdfjs' },
        { src: 'node_modules/pdfjs-dist/standard_fonts', dest: 'pdfjs' },
      ],
    }),
  ],
  server: {
    port: 5173,
    proxy: {
      '/api': 'http://127.0.0.1:8000',
    },
  },
  build: {
    target: 'es2022',
    outDir: 'dist',
    sourcemap: false,
  },
});
