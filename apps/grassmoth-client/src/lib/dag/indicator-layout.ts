import type { ConstructId, ConstructSpec, IndicatorId } from "@grassmoth/api-types";
import type { SpecGlyph, SpecPlots } from "@/lib/model-asset/spec-plots";

export interface IndicatorStackStyle {
  readonly chartHeight: number;
  readonly caption?: (id: IndicatorId) => readonly string[] | null;
}

export interface IndicatorBox {
  readonly id: IndicatorId;
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
  readonly chartHeight: number;
  readonly name: readonly string[];
  readonly caption: readonly string[];
  readonly distribution: Extract<SpecGlyph, { kind: "distribution" }>;
  readonly reads: readonly ConstructId[];
}

/** Break long words too. The renderer uses the same fixed-width type for these lines. */
export function wrapLabel(text: string, columns: number): string[] {
  const lines: string[] = [];
  let line = "";
  for (let word of text.split(/\s+/u)) {
    if (line && line.length + 1 + word.length > columns) {
      lines.push(line);
      line = "";
    }
    while (word.length > columns) {
      lines.push(word.slice(0, columns));
      word = word.slice(columns);
    }
    line = [line, word].filter(Boolean).join(" ");
  }
  if (line) lines.push(line);
  return lines;
}

export const FUNCTION_CHART_HEIGHT = 46;

export function functionHeight(lines: number, panels: number): number {
  return 10 + lines * 14 + panels * (FUNCTION_CHART_HEIGHT + (panels > 1 ? 14 : 0));
}

export const INDICATOR_LAW_HEIGHT = 50;
export const INDICATOR_LINE_HEIGHT = 14;

export function indicatorStack(
  construct: ConstructSpec,
  cardHeight: number,
  plots: SpecPlots,
  style?: IndicatorStackStyle,
): IndicatorBox[] {
  const x = 28;
  const width = 250;
  const chartHeight = style?.chartHeight ?? INDICATOR_LAW_HEIGHT;
  let y = cardHeight + 16;
  return construct.indicators.flatMap(({ observation }) => {
    const distribution = plots.glyphs.get(observation.id);
    if (distribution?.kind !== "distribution") return [];
    const response = plots.glyphs.get(`${observation.id}/response`);
    const reads =
      response?.kind === "response"
        ? response.slices.flatMap((s) => (s.input === null ? [] : [s.input]))
        : [];
    const name = wrapLabel(distribution.label, Math.floor((width - 28) / 6.7));
    const rawCaption = style?.caption?.(observation.id) ?? [distribution.law.family];
    const caption = rawCaption.flatMap((s) => wrapLabel(s, Math.floor((width - 20) / 5.9)));
    const height = 12 + (name.length + caption.length) * INDICATOR_LINE_HEIGHT + chartHeight;
    const box: IndicatorBox = {
      id: observation.id,
      x,
      y,
      width,
      height,
      chartHeight,
      name,
      caption,
      distribution,
      reads,
    };
    y += height + 7;
    return [box];
  });
}
