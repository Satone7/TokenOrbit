# TokenOrbit

3D Residual Stream Visualizer for LLM Decode Trajectories.

**Benchmark Architecture**: `Qwen4-35B-A3B` (`hidden_size=2048`, 40 layers with 3:1 hybrid attention `[3 × Gated DeltaNet + 1 × QSA]`, 256-choose-8 MoE FFN with 1 shared expert, and shallow Per-Layer Embedding [PLE] injection), with full backward compatibility for standard Dense Transformer models.

## Monorepo Layout

```text
TokenOrbit/
├── shared/
│   └── schema/
│       ├── trace-protocol.md   # Trace JSON v1.0.0 protocol & mathematical invariants
│       ├── trace.ts            # Shared TypeScript definitions
│       └── index.ts            # Barrel exports
├── backend/                    # Python 3.11+ (managed by uv / pyproject.toml)
│   ├── core/
│   │   ├── schema.py           # Pydantic v2 Trace schema + high-dim raw trace models
│   │   ├── normalization.py    # Norm/direction decoupling (Unit Sphere, RMSNorm, Raw)
│   │   ├── projector.py        # Linear 3D projectors (semantic_target, global_pca, layer_pca)
│   │   ├── logit_lens.py       # Logit Lens Top-K + Shannon entropy
│   │   └── trace_builder.py    # High-dim trace -> multi-projection TraceDocument pipeline
│   ├── adapters/
│   │   ├── base.py             # Abstract BaseModelAdapter
│   │   ├── mock_qwen4.py       # MockQwen4Adapter (40L hybrid MoE + PLE) & MockDenseAdapter
│   │   └── cli.py              # CLI to export sample Trace JSON
│   ├── server/
│   │   └── app.py              # FastAPI service skeleton
│   └── tests/                  # pytest mathematical & integration test suite
└── frontend/                   # Vite + React + TypeScript + Tailwind CSS + Three.js (R3F/Drei)
    └── public/samples/
        └── qwen4-35b-mock.json # 40-layer, 12-token synthetic Qwen4-35B-A3B decode trace
```

## Quick Start

### Backend (Python 3.11+ with `uv`)

```bash
cd backend
uv sync --dev
uv run pytest
```

Generate the mock Qwen4-35B-A3B trace:

```bash
cd backend
uv run tokenorbit-mock --output ../frontend/public/samples/qwen4-35b-mock.json
```

Start the FastAPI backend:

```bash
cd backend
uv run uvicorn server.app:app --reload --port 8000
```

### Frontend (Vite + React + TypeScript + Three.js)

```bash
cd frontend
npm install
npm run dev
npm run build
```

## Core Mathematical Principles

1. **Strict Linear Projection (No UMAP/t-SNE in Vector Arrow Mode)**: Every 3D projection is a linear operator $P \in \mathbb{R}^{3 \times d}$ ($P P^\top = I_3$), preserving vector addition $P(h + \Delta) = P(h) + P(\Delta)$.
2. **Norm-Direction Decoupling**: Raw L2 norms (`raw_norm`) are preserved separately while directions undergo RMSNorm or Unit Sphere normalization before projection to prevent Massive Activations and layer-wise norm growth from collapsing 3D trajectories.
3. **Three Switchable Linear 3D Projectors**:
   - `semantic_target` (default): Modified Gram-Schmidt orthonormal basis from `[input_emb, top1_unemb, top2_unemb]` + projected Top-K candidate unembedding anchors.
   - `global_pca`: Fixed 3D PCA basis fitted on all normalized residual states across the entire generated sequence.
   - `layer_pca`: Local 3D PCA basis fitted on all layer states of the current token.
