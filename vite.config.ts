import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  // GitHub Pages 项目站点部署在子路径 /guandan/ 下
  base: '/guandan/',
  plugins: [react()],
  server: {
    // 采用轮询监听文件变化：在 macOS（尤其是 Downloads 等受保护目录）下，
    // 可避免原生 fsevents 监听偶发阻塞导致 dev server 启动挂起的问题
    watch: {
      usePolling: true,
      interval: 300,
    },
  },
})
