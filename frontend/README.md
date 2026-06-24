# Frontend

React + Vite + TypeScript 前端，包含首页、文档、文档处理、RAG 问答、会话历史和公开配置页面。

## 启动

在 `frontend/` 目录运行：

```powershell
corepack enable
pnpm install
pnpm run dev
```

`VITE_API_BASE_URL` 配置浏览器可访问的 FastAPI 地址，默认是 `http://localhost:8000`。前端不接收或保存 `DEEPSEEK_API_KEY`，也不直接调用模型供应商、ChromaDB 或 embedding 服务。

## 验证

```powershell
pnpm run typecheck
pnpm run lint
pnpm run build
```

后端返回的用户、文档和模型文本均作为普通 React 文本节点展示，不使用 HTML 注入。
