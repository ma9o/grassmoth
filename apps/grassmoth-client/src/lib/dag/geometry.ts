export interface Point {
  readonly x: number;
  readonly y: number;
}

export interface DagLayoutNode {
  readonly id: string;
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
}

export interface DagLayoutEdge {
  readonly id: string;
  readonly source: string;
  readonly target: string;
  /** Routed polyline: [startPoint, ...bendPoints, endPoint]. */
  readonly points: readonly Point[];
}

export interface DagLayoutResult {
  readonly width: number;
  readonly height: number;
  readonly nodes: readonly DagLayoutNode[];
  readonly edges: readonly DagLayoutEdge[];
}
