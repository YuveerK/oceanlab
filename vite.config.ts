import { defineConfig } from 'vite';

export default defineConfig({
  build: {
    target: 'es2022',
    sourcemap: true,
    chunkSizeWarningLimit: 4000,
    rollupOptions: {
      input: {
        main: 'index.html',
        gputest: 'gputest.html',
      },
    },
  },
  server: { port: 5173, strictPort: false },
});
