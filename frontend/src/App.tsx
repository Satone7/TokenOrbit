import { OrbitControls } from "@react-three/drei";
import { Canvas } from "@react-three/fiber";
import { useEffect, useState } from "react";
import {
  TRACE_SCHEMA_VERSION,
  type ProjectionMode,
  type TraceDocument,
} from "@shared/schema";

const SAMPLE_URL = "/samples/qwen4-35b-mock.json";

export function App() {
  const [trace, setTrace] = useState<TraceDocument | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [projection, setProjection] = useState<ProjectionMode>("semantic_target");

  useEffect(() => {
    let active = true;
    fetch(SAMPLE_URL)
      .then((res) => {
        if (!res.ok) {
          throw new Error(`HTTP ${res.status} while loading ${SAMPLE_URL}`);
        }
        return res.json() as Promise<TraceDocument>;
      })
      .then((doc) => {
        if (active) {
          setTrace(doc);
          setProjection(doc.default_projection);
        }
      })
      .catch((err: unknown) => {
        if (active) {
          setError(err instanceof Error ? err.message : String(err));
        }
      });
    return () => {
      active = false;
    };
  }, []);

  return (
    <main className="min-h-screen bg-slate-950 text-slate-100 p-6 flex flex-col gap-6">
      <header className="flex flex-wrap items-baseline justify-between gap-2 border-b border-slate-800 pb-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-cyan-300">
            TokenOrbit
          </h1>
          <p className="text-sm text-slate-400">
            Phase 1 Scaffold — 3D Residual Stream Visualizer (Schema v
            {TRACE_SCHEMA_VERSION})
          </p>
        </div>
        {trace && (
          <div className="text-xs font-mono text-slate-300 bg-slate-900 border border-slate-800 rounded px-3 py-1.5">
            {trace.model.name} · {trace.model.num_layers}L · d=
            {trace.model.hidden_size} · {trace.tokens.length} tokens · mode=
            {projection}
          </div>
        )}
      </header>

      {error && (
        <div className="rounded border border-rose-700 bg-rose-950/60 px-4 py-3 text-sm text-rose-200">
          Failed to load sample trace: {error}
        </div>
      )}

      <section className="grid grid-cols-1 lg:grid-cols-3 gap-6 flex-1">
        <div className="lg:col-span-2 rounded-lg border border-slate-800 bg-slate-900/60 overflow-hidden min-h-[360px]">
          <Canvas camera={{ position: [2.2, 1.8, 2.2], fov: 45 }}>
            <color attach="background" args={["#020617"]} />
            <ambientLight intensity={0.6} />
            <directionalLight position={[4, 5, 3]} intensity={1.1} />
            <gridHelper args={[4, 16, "#1e293b", "#0f172a"]} />
            <axesHelper args={[1.2]} />
            <mesh>
              <octahedronGeometry args={[0.25, 0]} />
              <meshStandardMaterial color="#22d3ee" wireframe />
            </mesh>
            <OrbitControls makeDefault />
          </Canvas>
        </div>

        <aside className="rounded-lg border border-slate-800 bg-slate-900/60 p-4 flex flex-col gap-3 text-sm">
          <h2 className="font-medium text-slate-200">Trace Payload Status</h2>
          {trace ? (
            <dl className="grid grid-cols-2 gap-y-2 text-xs font-mono text-slate-300">
              <dt className="text-slate-500">Trace ID</dt>
              <dd className="truncate">{trace.trace_id}</dd>
              <dt className="text-slate-500">Architecture</dt>
              <dd>{trace.model.family}</dd>
              <dt className="text-slate-500">MoE</dt>
              <dd>
                {trace.model.moe_config
                  ? `${trace.model.moe_config.num_routed_experts}E top-${trace.model.moe_config.num_experts_per_tok} + ${trace.model.moe_config.num_shared_experts}S`
                  : "Dense"}
              </dd>
              <dt className="text-slate-500">PLE Layers</dt>
              <dd>{trace.model.ple_layers.join(", ") || "None"}</dd>
              <dt className="text-slate-500">Normalization</dt>
              <dd>{trace.normalization}</dd>
              <dt className="text-slate-500">Projections</dt>
              <dd>{trace.available_projections.join(", ")}</dd>
            </dl>
          ) : (
            <p className="text-xs text-slate-400">Loading sample trace...</p>
          )}
        </aside>
      </section>
    </main>
  );
}
