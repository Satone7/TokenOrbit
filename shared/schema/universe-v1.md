# Universe Pack v1

A vocabulary map consists of `NAME.universe.json` and `NAME.universe.bin`. An aligned `NAME.json` is a standard TraceDocument 1.0.0 with an optional `universe_projections` object on each token. Omitting that object preserves legacy output. The viewport only draws aligned stars when the selected space and basis match.

## Projection

Normalize each vocabulary row with the trace's normalization mode. Fit an orthonormal three-row basis `P` and mean `mu` on the **full** normalized table before sampling. The reference implementation uses randomized SVD on the transpose, a fixed seed, four power steps with QR, a canonical sign for each principal component and two passes of modified Gram–Schmidt. A sampled map keeps all requested prompt, input, output, lens and anchor IDs. A limit too small to hold these IDs fails explicitly.

For normalized states `a` and `b`, the point projection is `P(a - mu)`. A displacement projects as `P(b - a)`. Subtract the mean once for points and never for deltas. This gives `P(a - mu) + P(b - a) = P(b - mu)`. The layer updates, optional PLE and split MoE use exactly the same endpoint decomposition as the standard linear projections. Trace coordinates retain float64 precision. Star quantization is confined to display and nearest-neighbor lookup.

Each `universe_projections.output` or `.input` entry has the shape of `TokenProjectionView` plus `basis_id`. It carries vocabulary PCA metadata with `mode = "global_pca"`, three vocabulary axis labels and no anchors. The existing `projections.global_pca` is still fitted on residuals. A tied model stores only `output` for both roles. An untied model fits both tables separately and also projects the trajectory twice. Reprojecting an arbitrary legacy 3D trace would require the original hidden states.

## Index

The root object is `{"version":1,"spaces":{"output":{...},"input":{...}}}`. For each space the metadata records

- `version`, `space`, `vocab_size`, `rendered_count`, `is_full_vocab`, `is_tied`
- `normalization`, `axis_labels[3]`, `explained_variance_ratio[3]`, `orthonormality_error`
- `category_counts[6]` in CJK, Latin, digits, code/symbols, special and other order, using IDs 0 through 5
- `radius`, the 98.5th percentile of full-table 3D distance from the origin, and `pos_scale`, a positive float32 shared across axes
- `basis_f64`, base64 of four contiguous little-endian float64 rows (the three rows of `P`, then `mu`). `basis_id` is the hexadecimal SHA-256 of the UTF-8 normalization name immediately followed by these decoded bytes. `weights_id` fingerprints the contiguous source weight bytes for saved real-model bases.
- `offset` and `length` in bytes, and `payload_sha256` of the compressed member. Slice the binary by these bounds **before** decompression.

## Binary member

Each space is one independent gzip member. Let `N = rendered_count`. Fixed-width fields are byte-shuffled within each column group before gzip. For a group of width `W` and start `B`, byte `j` of row `i` is at `B + j*N + i`. Restore little-endian row order before casting. This makes sequential IDs and high bytes cheap to compress.

| Start | Width per row | Value |
|---|---|---|
| 0 | 6 | Three signed int16 coordinates in XYZ order. Multiply by `pos_scale`. |
| 6N | 1 | uint8 category |
| 7N | 1 | uint8 residual of normalized logarithmic brightness |
| 8N | 4 | uint32 token ID, unique and ascending |
| 12N | 4 | float32 original L2 norm |
| 16N | variable | UTF-8 text for the N rows, separated by NUL without a trailing delimiter |

Brightness is based on log(1 + original L2 norm), clipped at the full table's 1st and 99th percentiles. The stored byte is a lossless difference from a linear prediction. For `[start, gain] = magnitude_predictor`, recover the shader's uint8 value as `(stored + floor(clamp((norm - start) * gain, 0, 255))) mod 256` using float64 arithmetic.

Escape byte `01` as `01 01` and embedded NUL as `01 30` before joining the UTF-8 table. A field consisting of `01 23` expands to `#` followed by the decimal token ID. Use `#ID` for reserved or padded rows with no decoded text. Preserve leading spaces. Byte fragments that are invalid in isolation may use their tokenizer spelling.

The uncompressed coordinate, category and magnitude stream uses 8 bytes per star. A complete pack also carries IDs, raw norms and variable-length text. Its compressed size depends on the vocabulary and number of independent spaces. The real tied Qwen2.5-0.5B-Instruct pack with 151,936 rows measures about 1.87 MB including the dictionary.

## Live transport

`GET /api/v1/universe/meta` returns a single space's metadata. `GET /api/v1/universe/binary` returns its gzip **payload** as `application/octet-stream` with `X-Universe-Basis`. Treat the member offset as zero. Pass identical query parameters to both endpoints.

- `adapter=mock_qwen4|mock_dense|hf` and `model_id` for a local or locally cached HF model
- `space=output|input`, `max_points=0` for all rows or a positive sample limit, and `normalization=unit_sphere|rms_norm|none`
- `basis_id` from a live token to request its precise frame and reject accidental mismatches. In particular, different mock prompts and seeds can produce different frames.

The server never loads a transformer backbone for these GET requests. For a pinned real example it reuses the saved frame only when the weight fingerprint and normalization match. The binary response for a tied input request is the same output member. If the model has no supported vocabulary weights, decode can still produce a legacy trajectory.
