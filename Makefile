SHELL := /bin/bash
export PATH := $(HOME)/.local/bin:$(PATH)

.PHONY: help install dev test sample backend frontend

help:
	@echo "TokenOrbit — Available targets:"
	@echo "  make install   Install backend (uv) and frontend (npm) dependencies"
	@echo "  make dev       Start FastAPI (:8000) and Vite (:5173) concurrently (Ctrl-C stops both)"
	@echo "  make test      Run backend pytest suite and frontend production build"
	@echo "  make sample    Regenerate frontend/public/samples/qwen4-35b-mock.json"

install:
	cd backend && uv sync --dev
	cd frontend && npm install

dev:
	@echo "[TokenOrbit] Starting FastAPI (:8000) + Vite (:5173)..."
	@set -e; \
	trap 'echo ""; echo "[TokenOrbit] Shutting down..."; kill 0' INT TERM EXIT; \
	(cd backend && uv run uvicorn server.app:app --reload --host 127.0.0.1 --port 8000) & \
	(cd frontend && npm run dev) & \
	wait

backend:
	cd backend && uv run uvicorn server.app:app --reload --host 127.0.0.1 --port 8000

frontend:
	cd frontend && npm run dev

test:
	cd backend && uv run pytest
	cd frontend && npm run build

sample:
	cd backend && uv run tokenorbit-trace --adapter mock_qwen4 --max-new-tokens 12 --output ../frontend/public/samples/qwen4-35b-mock.json
