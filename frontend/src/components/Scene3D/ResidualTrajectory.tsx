import { memo, useMemo } from "react";
import * as THREE from "three";
import type { ProjectionMode, TokenTrace, Vec3 } from "@shared/schema";
import { VECTOR_COLORS } from "../../constants/colors";
import type { LayerVisibilityState, TimelineStep } from "../../types/visualizer";
import {
  addVec3,
  getStepIndexForLayer,
  getStepIndexForSubstep,
  scaleVec3,
} from "../../utils/traceTimeline";
import { VectorArrow } from "./VectorArrow";

// Shared geometries for nodes & markers
const NODE_SPHERE_GEO = new THREE.SphereGeometry(1, 14, 14);
const H0_DIAMOND_GEO = new THREE.OctahedronGeometry(1, 0);
const RING_GEO = new THREE.TorusGeometry(1.75, 0.14, 10, 32);

export interface ResidualTrajectoryProps {
  token: TokenTrace;
  projectionMode: ProjectionMode;
  steps: TimelineStep[];
  activeStepIndex: number;
  hoveredStepIndex: number | null;
  progressiveMode: boolean;
  visibility: LayerVisibilityState;
  sceneScale: number;
  onSelectStep: (stepIndex: number) => void;
  onHoverStep: (stepIndex: number | null) => void;
}

export const ResidualTrajectory = memo(function ResidualTrajectory({
  token,
  projectionMode,
  steps,
  activeStepIndex,
  hoveredStepIndex,
  progressiveMode,
  visibility,
  sceneScale,
  onSelectStep,
  onHoverStep,
}: ResidualTrajectoryProps) {
  const view = token.projections[projectionMode];

  // Precompute log-norm range across layers for smooth node radius / glow mapping
  const normStats = useMemo(() => {
    const norms = token.layers.map((l) => Math.log1p(Math.max(0, l.raw_norm)));
    const minLog = norms.length ? Math.min(...norms) : 0;
    const maxLog = norms.length ? Math.max(...norms) : 1;
    const span = Math.max(maxLog - minLog, 1e-6);
    return { minLog, span };
  }, [token.layers]);

  // Fast lookup map: `${layerIdx}:${stage}` -> stepIndex
  const substepIndexMap = useMemo(() => {
    const map = new Map<string, number>();
    for (const s of steps) {
      map.set(`${s.layerIdx}:${s.stage}`, s.index);
    }
    return map;
  }, [steps]);

  const activeStep = steps[activeStepIndex] ?? steps[0];
  const hoveredStep =
    hoveredStepIndex !== null ? steps[hoveredStepIndex] ?? null : null;

  const h0Pos = scaleVec3(view.h0_3d, sceneScale);
  const h0Selected = activeStep?.stage === "h0";
  const h0Hovered = hoveredStep?.stage === "h0";

  const stepVisibility = (stepIdx: number): { show: boolean; opacity: number } => {
    if (!progressiveMode) {
      return { show: true, opacity: stepIdx === activeStepIndex ? 1.0 : 0.88 };
    }
    if (stepIdx <= activeStepIndex) {
      return { show: true, opacity: stepIdx === activeStepIndex ? 1.0 : 0.94 };
    }
    if (visibility.futurePreview) {
      return { show: true, opacity: 0.14 };
    }
    return { show: false, opacity: 0 };
  };

  return (
    <group>
      {/* Initial Embedding Marker (h0) */}
      <group position={h0Pos}>
        <mesh
          geometry={H0_DIAMOND_GEO}
          scale={h0Selected || h0Hovered ? [0.036, 0.036, 0.036] : [0.028, 0.028, 0.028]}
          onClick={(e) => {
            e.stopPropagation();
            onSelectStep(0);
          }}
          onPointerOver={(e) => {
            e.stopPropagation();
            document.body.style.cursor = "pointer";
            onHoverStep(0);
          }}
          onPointerOut={(e) => {
            e.stopPropagation();
            document.body.style.cursor = "auto";
            onHoverStep(null);
          }}
        >
          <meshStandardMaterial
            color={VECTOR_COLORS.h0}
            emissive={VECTOR_COLORS.h0Ring}
            emissiveIntensity={h0Selected ? 1.5 : 0.9}
            roughness={0.2}
            metalness={0.3}
          />
        </mesh>
        <mesh
          geometry={RING_GEO}
          scale={h0Selected ? [0.036, 0.036, 0.036] : [0.027, 0.027, 0.027]}
          rotation={[Math.PI / 2.4, 0, 0]}
        >
          <meshBasicMaterial
            color={h0Selected ? "#ffffff" : VECTOR_COLORS.h0Ring}
            transparent
            opacity={h0Selected ? 0.9 : 0.55}
          />
        </mesh>
      </group>

      {/* Per-layer residual arrows and norm-encoded output nodes */}
      {token.layers.map((layer, idx) => {
        const proj = view.layers[idx];
        if (!proj) return null;

        const isDeltaNet = layer.attn_type === "deltanet";
        const attnColor = isDeltaNet
          ? VECTOR_COLORS.deltanet
          : VECTOR_COLORS.qsa;

        const attnStepIdx =
          substepIndexMap.get(`${layer.layer_idx}:attn`) ??
          getStepIndexForSubstep(steps, layer.layer_idx, "attn");
        const ffnStepIdx =
          substepIndexMap.get(`${layer.layer_idx}:ffn`) ??
          getStepIndexForSubstep(steps, layer.layer_idx, "ffn");
        const pleStepIdx = layer.has_ple
          ? (substepIndexMap.get(`${layer.layer_idx}:ple`) ??
            getStepIndexForSubstep(steps, layer.layer_idx, "ple"))
          : -1;
        const layerEndStepIdx = getStepIndexForLayer(steps, layer.layer_idx);

        const attnVis = stepVisibility(attnStepIdx);
        const ffnVis = stepVisibility(ffnStepIdx);
        const pleVis =
          pleStepIdx >= 0 ? stepVisibility(pleStepIdx) : { show: false, opacity: 0 };
        const nodeVis = stepVisibility(layerEndStepIdx);

        const showAttnArrow =
          attnVis.show && (isDeltaNet ? visibility.deltanet : visibility.qsa);
        const showFfnArrow = ffnVis.show && visibility.ffn;
        const showPleArrow =
          pleVis.show && visibility.ple && proj.delta_ple_3d !== null;

        const pPre = scaleVec3(proj.h_pre_3d, sceneScale);
        const pAttn = scaleVec3(proj.h_after_attn_3d, sceneScale);
        const pFfn = scaleVec3(proj.h_after_ffn_3d, sceneScale);
        const pOut = scaleVec3(proj.h_out_3d, sceneScale);

        // Norm-encoded node radius and glow
        const logNorm = Math.log1p(Math.max(0, layer.raw_norm));
        const normFrac = Math.min(
          1,
          Math.max(0, (logNorm - normStats.minLog) / normStats.span)
        );
        const baseNodeRadius = 0.01 + 0.017 * normFrac;
        const isLayerSelected = activeStep?.layerIdx === layer.layer_idx;
        const isLayerHovered = hoveredStep?.layerIdx === layer.layer_idx;
        const nodeRadius =
          isLayerSelected || isLayerHovered
            ? baseNodeRadius * 1.42
            : baseNodeRadius;

        // Node tint reflects layer mechanism (violet for PLE layers, amber for QSA, cyan for DeltaNet)
        const nodeColor = layer.has_ple
          ? VECTOR_COLORS.ple
          : layer.attn_type === "qsa"
            ? VECTOR_COLORS.qsa
            : VECTOR_COLORS.deltanet;

        const canSplitMoe = visibility.splitMoe && proj.moe !== null;
        const moeMidPoint: Vec3 | null =
          canSplitMoe && proj.moe
            ? scaleVec3(
                addVec3(proj.h_after_attn_3d, proj.moe.shared_delta_3d),
                sceneScale
              )
            : null;

        return (
          <group key={layer.layer_idx}>
            {/* 1. Attention delta arrow (DeltaNet cyan / QSA or Standard amber) */}
            {showAttnArrow && (
              <VectorArrow
                start={pPre}
                end={pAttn}
                color={attnColor}
                radius={isDeltaNet ? 0.0048 : 0.0066}
                opacity={attnVis.opacity}
                highlighted={
                  activeStepIndex === attnStepIdx ||
                  hoveredStepIndex === attnStepIdx
                }
                interactive={attnVis.opacity > 0.2}
                onClick={() => onSelectStep(attnStepIdx)}
                onPointerOver={() => onHoverStep(attnStepIdx)}
                onPointerOut={() => onHoverStep(null)}
              />
            )}

            {/* 2. FFN / MoE delta arrow (either unified emerald or Split MoE shared + routed) */}
            {showFfnArrow && !canSplitMoe && (
              <VectorArrow
                start={pAttn}
                end={pFfn}
                color={VECTOR_COLORS.ffn}
                radius={0.0052}
                opacity={ffnVis.opacity}
                highlighted={
                  activeStepIndex === ffnStepIdx ||
                  hoveredStepIndex === ffnStepIdx
                }
                interactive={ffnVis.opacity > 0.2}
                onClick={() => onSelectStep(ffnStepIdx)}
                onPointerOver={() => onHoverStep(ffnStepIdx)}
                onPointerOut={() => onHoverStep(null)}
              />
            )}

            {showFfnArrow && canSplitMoe && moeMidPoint && (
              <>
                {/* Shared Expert sub-arrow (teal) */}
                <VectorArrow
                  start={pAttn}
                  end={moeMidPoint}
                  color={VECTOR_COLORS.moeShared}
                  radius={0.005}
                  opacity={ffnVis.opacity}
                  highlighted={
                    activeStepIndex === ffnStepIdx ||
                    hoveredStepIndex === ffnStepIdx
                  }
                  interactive={ffnVis.opacity > 0.2}
                  onClick={() => onSelectStep(ffnStepIdx)}
                  onPointerOver={() => onHoverStep(ffnStepIdx)}
                  onPointerOut={() => onHoverStep(null)}
                />
                {/* Split joint dot proving head-to-tail closure */}
                <mesh
                  geometry={NODE_SPHERE_GEO}
                  position={moeMidPoint}
                  scale={[0.0075, 0.0075, 0.0075]}
                >
                  <meshBasicMaterial
                    color="#e2e8f0"
                    transparent
                    opacity={ffnVis.opacity * 0.9}
                  />
                </mesh>
                {/* Routed Experts sub-arrow (bright green) */}
                <VectorArrow
                  start={moeMidPoint}
                  end={pFfn}
                  color={VECTOR_COLORS.moeRouted}
                  radius={0.0054}
                  opacity={ffnVis.opacity}
                  highlighted={
                    activeStepIndex === ffnStepIdx ||
                    hoveredStepIndex === ffnStepIdx
                  }
                  interactive={ffnVis.opacity > 0.2}
                  onClick={() => onSelectStep(ffnStepIdx)}
                  onPointerOver={() => onHoverStep(ffnStepIdx)}
                  onPointerOut={() => onHoverStep(null)}
                />
              </>
            )}

            {/* 3. PLE injection arrow (violet) */}
            {showPleArrow && (
              <VectorArrow
                start={pFfn}
                end={pOut}
                color={VECTOR_COLORS.ple}
                radius={0.0068}
                opacity={pleVis.opacity}
                highlighted={
                  activeStepIndex === pleStepIdx ||
                  hoveredStepIndex === pleStepIdx
                }
                interactive={pleVis.opacity > 0.2}
                onClick={() => onSelectStep(pleStepIdx)}
                onPointerOver={() => onHoverStep(pleStepIdx)}
                onPointerOut={() => onHoverStep(null)}
              />
            )}

            {/* 4. Layer output state node (size & glow mapped to relative raw_norm) */}
            {nodeVis.show && (
              <group position={pOut}>
                <mesh
                  geometry={NODE_SPHERE_GEO}
                  scale={[nodeRadius, nodeRadius, nodeRadius]}
                  onClick={(e) => {
                    e.stopPropagation();
                    onSelectStep(layerEndStepIdx);
                  }}
                  onPointerOver={(e) => {
                    e.stopPropagation();
                    document.body.style.cursor = "pointer";
                    onHoverStep(layerEndStepIdx);
                  }}
                  onPointerOut={(e) => {
                    e.stopPropagation();
                    document.body.style.cursor = "auto";
                    onHoverStep(null);
                  }}
                >
                  <meshStandardMaterial
                    color={isLayerSelected ? "#ffffff" : nodeColor}
                    emissive={nodeColor}
                    emissiveIntensity={
                      isLayerSelected
                        ? 1.5
                        : isLayerHovered
                          ? 1.15
                          : nodeVis.opacity > 0.3
                            ? 0.32 + 0.85 * normFrac
                            : 0.05
                    }
                    roughness={0.28}
                    metalness={0.2}
                    transparent={nodeVis.opacity < 0.99}
                    opacity={nodeVis.opacity}
                  />
                </mesh>

                {/* Active selection reticle */}
                {isLayerSelected && (
                  <mesh
                    geometry={RING_GEO}
                    scale={[nodeRadius * 1.15, nodeRadius * 1.15, nodeRadius * 1.15]}
                    rotation={[Math.PI / 3, Math.PI / 4, 0]}
                  >
                    <meshBasicMaterial
                      color="#ffffff"
                      transparent
                      opacity={0.85}
                    />
                  </mesh>
                )}
              </group>
            )}
          </group>
        );
      })}

      {/* Active substep endpoint cursor reticle when inspecting mid-layer attn/ffn */}
      {activeStep && activeStep.stage !== "h0" && (
        <mesh
          geometry={NODE_SPHERE_GEO}
          position={scaleVec3(activeStep.endPos, sceneScale)}
          scale={[0.022, 0.022, 0.022]}
        >
          <meshBasicMaterial
            color="#ffffff"
            wireframe
            transparent
            opacity={0.75}
          />
        </mesh>
      )}
    </group>
  );
});
