SHELL := /bin/bash
export PATH := $(HOME)/.local/bin:$(PATH)

.PHONY: help install install-skill dev test sample backend frontend

help:
	@echo "TokenOrbit — Available targets:"
	@echo "  make install   Install backend (uv) and frontend (npm) dependencies"
	@echo "  make install-skill  Link the raw capture skill into ~/.agents/skills"
	@echo "  make dev       Start FastAPI (:8000) and Vite (:5173) concurrently (Ctrl-C stops both)"
	@echo "  make test      Run backend pytest suite and frontend production build"
	@echo "  make sample    Regenerate frontend/public/samples/qwen4-35b-mock.json"

install:
	cd backend && uv sync --dev
	cd frontend && npm install

install-skill:
	@set -e; \
	src="$(CURDIR)/skills/tokenorbit-trace-export"; \
	dst="$(HOME)/.agents/skills/tokenorbit-trace-export"; \
	mkdir -p "$$(dirname "$$dst")"; \
	if [[ "$$dst" -ef "$$src" ]]; then echo "Already installed at $$dst"; \
	elif [[ -e "$$dst" || -L "$$dst" ]]; then echo "Refusing to replace existing $$dst" >&2; exit 1; \
	else ln -s "$$src" "$$dst"; echo "Linked $$dst"; fi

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
