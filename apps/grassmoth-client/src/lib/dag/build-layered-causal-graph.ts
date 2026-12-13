import type {
  CausalEdgeSpec,
  ConstructId,
  ConstructSpec,
  DynamicsMechanismSpec,
  MechanismId,
} from "@grassmoth/api-types";
import { expressionStates } from "@/lib/model-asset/expression-evaluation";
import type { EntitySelection } from "@/lib/model-asset/selection";

/** Card sizes shared by the layout and the drawing. */
export interface GraphDensity {
  /** A construct's own card: title band and chart strip. */
  readonly state: {
    readonly width: number;
    readonly title: number;
    readonly strip: number;
    readonly height: number;
  };
  /** An exogenous construct: its name and its path on one line. */
  readonly chip: { readonly width: number; readonly height: number };
}

export const GRAPH_DENSITY: GraphDensity = {
  state: { width: 278, title: 36, strip: 64, height: 112 },
  chip: { width: 236, height: 32 },
};

/** One mechanism, read as a term of the construct it drives. */
export interface MechanismTerm {
  readonly mechanism: DynamicsMechanismSpec;
  /** The construct or edge that declares it; selecting the term opens its owner. */
  readonly owner: Extract<EntitySelection, { kind: "construct" | "edge" }>;
  /** The states its expression reads, in declaration order. */
  readonly reads: readonly ConstructId[];
}

export type LayeredGraphNodeMeta =
  | {
      readonly kind: "construct";
      readonly construct: ConstructSpec;
      readonly rows: readonly MechanismTerm[];
    }
  | { readonly kind: "exogenous"; readonly construct: ConstructSpec };

/** One drawn arrow: an edge into the mechanism term that reads its cause, or into the effect's card. */
export interface LayeredGraphArrowMeta {
  readonly edge: CausalEdgeSpec;
  readonly cause: ConstructSpec;
  readonly effect: ConstructSpec;
  readonly row: MechanismTerm | null;
}

export interface LayeredGraphBundle {
  readonly density: GraphDensity;
  readonly nodeMeta: ReadonlyMap<string, LayeredGraphNodeMeta>;
  readonly arrowMeta: ReadonlyMap<string, LayeredGraphArrowMeta>;
  /** Each mechanism's term and the construct whose card holds it. */
  readonly rows: ReadonlyMap<
    MechanismId,
    { readonly row: MechanismTerm; readonly effect: ConstructId }
  >;
}

/** Each construct's direct causes, or its direct effects. */
type Neighbours = ReadonlyMap<ConstructId, readonly ConstructId[]>;

/** Direct causes and effects of each construct, with self-loops set aside. */
function adjacency(edges: readonly CausalEdgeSpec[]): {
  readonly causes: Neighbours;
  readonly effects: Neighbours;
} {
  const causes = new Map<ConstructId, ConstructId[]>();
  const effects = new Map<ConstructId, ConstructId[]>();
  for (const edge of edges) {
    if (edge.cause.id === edge.effect.id) continue;
    causes.set(edge.effect.id, [...(causes.get(edge.effect.id) ?? []), edge.cause.id]);
    effects.set(edge.cause.id, [...(effects.get(edge.cause.id) ?? []), edge.effect.id]);
  }
  return { causes, effects };
}

/** States in causal order: a depth-first finish order from the exogenous inputs, reversed. */
function causalStates(
  constructs: readonly ConstructSpec[],
  effects: Neighbours,
  exogenous: (id: ConstructId) => boolean,
): ConstructId[] {
  const visited = new Set<ConstructId>();
  const finished: ConstructId[] = [];
  const visit = (id: ConstructId): void => {
    visited.add(id);
    for (const next of effects.get(id) ?? []) if (!visited.has(next)) visit(next);
    finished.push(id);
  };
  for (const construct of constructs.toSorted(
    (a, b) => Number(exogenous(b.id)) - Number(exogenous(a.id)),
  )) {
    if (!visited.has(construct.id)) visit(construct.id);
  }
  return finished.toReversed().filter((id) => !exogenous(id));
}

/** The outcome and every construct with a causal path into it. */
function ancestorsOf(outcome: ConstructId | null, causes: Neighbours): ReadonlySet<ConstructId> {
  const ancestors = new Set<ConstructId>();
  const pending = outcome === null ? [] : [outcome];
  for (let id = pending.pop(); id !== undefined; id = pending.pop()) {
    if (ancestors.has(id)) continue;
    ancestors.add(id);
    pending.push(...(causes.get(id) ?? []));
  }
  return ancestors;
}

/**
 * The layout's model order: each state follows the exogenous inputs it is the first to read,
 * in causal order with feedback set aside. States that reach the outcome come last, so the
 * question's block reads last.
 */
function readingOrder(
  constructs: readonly ConstructSpec[],
  edges: readonly CausalEdgeSpec[],
  outcome: ConstructId | null,
): ConstructSpec[] {
  const byId = new Map(constructs.map((construct) => [construct.id, construct] as const));
  const { causes, effects } = adjacency(edges);
  const exogenous = (id: ConstructId) => byId.get(id)?.role === "exogenous";
  const states = causalStates(constructs, effects, exogenous);
  const ancestors = ancestorsOf(outcome, causes);
  const placed = new Set<ConstructId>();
  const order: ConstructSpec[] = [];
  const place = (id: ConstructId) => {
    const construct = byId.get(id);
    if (!construct || placed.has(id)) return;
    placed.add(id);
    order.push(construct);
  };
  for (const id of [
    ...states.filter((state) => !ancestors.has(state)),
    ...states.filter((state) => ancestors.has(state)),
  ]) {
    for (const cause of causes.get(id) ?? []) if (exogenous(cause)) place(cause);
    place(id);
  }
  for (const construct of constructs) place(construct.id);
  return order;
}

/**
 * The terms that drive a construct: its own dynamics first, then the mechanisms its incoming
 * edges declare, by their causes' place in the reading order.
 */
function mechanismTerms(
  construct: ConstructSpec,
  edges: readonly CausalEdgeSpec[],
  rank: ReadonlyMap<ConstructId, number>,
): MechanismTerm[] {
  return [
    ...construct.dynamics.map((mechanism) => ({
      mechanism,
      owner: { kind: "construct", id: construct.id } as const,
    })),
    ...edges
      .filter((edge) => edge.effect.id === construct.id)
      .toSorted((a, b) => (rank.get(a.cause.id) ?? 0) - (rank.get(b.cause.id) ?? 0))
      .flatMap((edge) =>
        edge.mechanisms.map((mechanism) => ({
          mechanism,
          owner: { kind: "edge", id: edge.id } as const,
        })),
      ),
  ].map(({ mechanism, owner }) => ({
    mechanism,
    owner,
    reads: expressionStates([mechanism.expression]),
  }));
}

/** The terms an edge ends on: those that read its cause, else the terms the edge declares. */
function endsOf(edge: CausalEdgeSpec, terms: readonly MechanismTerm[]): readonly MechanismTerm[] {
  const readers = terms.filter((term) => term.reads.includes(edge.cause.id));
  const owned = terms.filter((term) => term.owner.kind === "edge" && term.owner.id === edge.id);
  return readers.length > 0 ? readers : owned;
}

/** An edge between two drawn constructs, before it is matched to the terms it ends on. */
type Link = Omit<LayeredGraphArrowMeta, "row">;

/** An edge's arrows: one into each term it ends on, or one into the card when it ends on none. */
function linkArrows(
  link: Link,
  ends: readonly MechanismTerm[],
): readonly (readonly [string, LayeredGraphArrowMeta])[] {
  if (ends.length === 0) {
    return [[`${link.edge.id}>card`, { ...link, row: null }]];
  }
  return ends.map((row) => [`${link.edge.id}>${row.mechanism.id}`, { ...link, row }] as const);
}

/**
 * Group terms by the construct they drive in causal reading order. Each edge ends on the terms
 * that read its cause, or on the effect's card when none does. Exogenous constructs are chips.
 */
export function buildLayeredCausalGraph(
  constructs: readonly ConstructSpec[],
  edges: readonly CausalEdgeSpec[],
  outcome: ConstructId | null,
): LayeredGraphBundle {
  const order = readingOrder(constructs, edges, outcome);
  const rank = new Map(order.map((construct, index) => [construct.id, index] as const));
  const byId = new Map(constructs.map((construct) => [construct.id, construct] as const));
  const endpoint = (id: ConstructId) => {
    const construct = byId.get(id);
    if (!construct) throw new Error(`Edge endpoint '${id}' is not a construct of this model.`);
    return construct;
  };
  const links = edges
    .filter((edge) => edge.cause.id !== edge.effect.id)
    .map((edge) => ({ edge, cause: endpoint(edge.cause.id), effect: endpoint(edge.effect.id) }));

  const placed = order.map((construct) => {
    const incoming = links.filter((link) => link.effect.id === construct.id);
    const terms: readonly MechanismTerm[] =
      construct.role === "exogenous" ? [] : mechanismTerms(construct, edges, rank);
    const meta: LayeredGraphNodeMeta =
      construct.role === "exogenous"
        ? { kind: "exogenous", construct }
        : { kind: "construct", construct, rows: terms };
    return {
      meta,
      rows: terms,
      arrows: incoming.flatMap((link) => linkArrows(link, endsOf(link.edge, terms))),
    };
  });

  return {
    density: GRAPH_DENSITY,
    nodeMeta: new Map(placed.map((item) => [item.meta.construct.id, item.meta])),
    arrowMeta: new Map(placed.flatMap((item) => item.arrows)),
    rows: new Map(
      placed.flatMap((item) =>
        item.rows.map(
          (row) => [row.mechanism.id, { row, effect: item.meta.construct.id }] as const,
        ),
      ),
    ),
  };
}
