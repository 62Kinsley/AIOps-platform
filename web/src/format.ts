// Number formatting for scores, costs and times.

export function score(value: number | null | undefined, digits = 2): string {
  return value === null || value === undefined ? "–" : value.toFixed(digits);
}

export function percent(value: number | null | undefined): string {
  return value === null || value === undefined ? "–" : `${Math.round(value * 100)}%`;
}

export function dollars(value: number | null | undefined): string {
  if (value === null || value === undefined) return "–";
  if (value === 0) return "$0";
  return value < 0.01 ? `$${value.toFixed(4)}` : `$${value.toFixed(value < 1 ? 3 : 2)}`;
}

export function seconds(value: number | null | undefined): string {
  if (value === null || value === undefined) return "–";
  return value < 1 ? `${value.toFixed(2)} s` : `${value.toFixed(value < 10 ? 1 : 0)} s`;
}

export function count(value: number | null | undefined, digits = 1): string {
  return value === null || value === undefined ? "–" : value.toFixed(digits);
}

export function duration(totalSeconds: number): string {
  const minutes = Math.floor(totalSeconds / 60);
  const rest = Math.round(totalSeconds % 60);
  return rest ? `${minutes} min ${rest} s` : `${minutes} min`;
}
