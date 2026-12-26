/** Keep work proportional to the display budget, including at the first/last token. */
export function tokenWindow(length: number, active: number, width = 64) {
  const start = Math.max(0, Math.min(length - width, active - Math.floor(width / 2)));
  return { start, end: Math.min(length, start + width) };
}

export function ghostIndices(length: number, active: number) {
  const { start, end } = tokenWindow(length, active, 25);
  const indices: number[] = [];
  for (let i = start; i < end; i++) if (i !== active) indices.push(i);
  // Uniformly sample the complement of the contiguous neighborhood.
  const remaining = length - (end - start);
  const count = Math.min(24, remaining);
  for (let i = 0; i < count; i++) {
    const rank = Math.round((i * (remaining - 1)) / Math.max(1, count - 1));
    indices.push(rank < start ? rank : rank + end - start);
  }
  return indices;
}
