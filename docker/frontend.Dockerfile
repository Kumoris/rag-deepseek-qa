FROM node:20-alpine AS build

WORKDIR /app
RUN corepack enable

COPY frontend/package.json frontend/pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile

COPY frontend ./

ARG VITE_API_BASE_URL=http://localhost:8000
ENV VITE_API_BASE_URL=$VITE_API_BASE_URL
RUN pnpm run build

FROM alpine:3.20

COPY --from=build /app/dist /app/dist

EXPOSE 5173

CMD ["httpd", "-f", "-p", "5173", "-h", "/app/dist"]
