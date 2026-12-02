import { svelte } from '@sveltejs/vite-plugin-svelte';
import { defineConfig } from 'vite';

// Admin SPA is served by the Server under /admin — assets must be relative.
export default defineConfig({
  base: '/admin/',
  plugins: [svelte()],
  build: { outDir: 'dist', emptyOutDir: true },
  server: {
    proxy: {
      '/api': { target: 'http://localhost:8300', changeOrigin: true }
    }
  }
});
