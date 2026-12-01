# Research RAG frontend — Vite build served by nginx.
#
# Vite compiles VITE_* values into the JavaScript bundle at BUILD time, so the
# backend URL is a build argument, not a runtime variable:
#   docker build --build-arg VITE_API_BASE_URL=https://<api-host> -t research-rag-web frontend/
#
# NOTE: VITE_API_KEY ends up readable in the browser bundle. It only stops casual
# drive-by use of the API; the backend's rate limiter is the real protection.
FROM node:22-alpine AS build
WORKDIR /web
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
ARG VITE_API_BASE_URL
ARG VITE_API_KEY=
ENV VITE_API_BASE_URL=$VITE_API_BASE_URL VITE_API_KEY=$VITE_API_KEY
RUN npm run build

FROM nginx:1.27-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /web/dist /usr/share/nginx/html
EXPOSE 80
