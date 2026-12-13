import type { CausalEdgeSpec, ConstructSpec } from "@grassmoth/api-types";
import { describe, expect, it } from "vitest";
import { baseline, modelFixture, outcome, treatment } from "@/lib/__fixtures__/model";
import { buildLayeredCausalGraph } from "@/lib/dag/build-layered-causal-graph";
import { placeComparisonOverlay } from "@/lib/dag/comparison-overlay";
import { modelEdges } from "@/lib/model-accessors";

const response: CausalEdgeSpec["mechanisms"][number] = {
  id: "mechanism:00000000000000000009",
  kind: "drift",
  expression: {
    kind: "binary",
    operator: "multiply",
    left: { kind: "state", construct_id: treatment.id },
    right: { kind: "state", construct_id: outcome.id },
  },
};
const constructs: readonly ConstructSpec[] = [
  { ...baseline, role: "exogenous" },
  treatment,
  outcome,
];
const edges = modelEdges(modelFixture).map((edge) =>
  edge.effect.id === outcome.id ? { ...edge, mechanisms: [response] } : edge,
);
const build = (items: readonly ConstructSpec[] = constructs) =>
  buildLayeredCausalGraph(items, edges, outcome.id);

describe("buildLayeredCausalGraph", () => {
  it("orders constructs causally, groups mechanisms under their effect, and maps edges to readers", () => {
    const built = build();
    const own = outcome.dynamics[0]?.id;
    const [bareEdge, mechanismEdge] = edges;
    if (!own || !bareEdge || !mechanismEdge) throw new Error("Missing model fixture terms.");
    expect([...built.nodeMeta.keys()]).toEqual([baseline.id, treatment.id, outcome.id]);
    expect(built.nodeMeta.get(baseline.id)?.kind).toBe("exogenous");
    expect(built.nodeMeta.get(treatment.id)?.kind).toBe("construct");
    const card = built.nodeMeta.get(outcome.id);
    if (card?.kind !== "construct") throw new Error("The outcome is drawn as a card.");
    expect(card.rows.map((row) => [row.mechanism.id, row.owner.kind])).toEqual([
      [own, "construct"],
      [response.id, "edge"],
    ]);
    expect(
      [...built.arrowMeta].map(([id, { edge, cause, effect, row }]) => [
        id,
        edge.id,
        cause.id,
        effect.id,
        row?.mechanism.id ?? null,
      ]),
    ).toEqual([
      [`${bareEdge.id}>card`, bareEdge.id, baseline.id, treatment.id, null],
      [
        `${mechanismEdge.id}>${response.id}`,
        mechanismEdge.id,
        treatment.id,
        outcome.id,
        response.id,
      ],
    ]);
    expect(
      [...built.rows].map(([id, { effect, row }]) => [id, effect, row.owner.kind, row.reads]),
    ).toEqual([
      [own, outcome.id, "construct", [outcome.id]],
      [response.id, outcome.id, "edge", [treatment.id, outcome.id]],
    ]);
  });

  it("preserves topology and graph identity when every display name changes", () => {
    const before = build();
    const after = build(constructs.map((item, index) => ({ ...item, name: `renamed ${index}` })));
    const nodes = (bundle: typeof before) =>
      [...bundle.nodeMeta].map(([id, meta]) => [
        id,
        meta.kind,
        meta.kind === "construct" ? meta.rows.map((row) => row.mechanism.id) : [],
      ]);
    const arrowIdentities = (bundle: typeof before) =>
      [...bundle.arrowMeta].map(([id, { edge, cause, effect, row }]) => [
        id,
        edge.id,
        cause.id,
        effect.id,
        row?.mechanism.id ?? null,
      ]);
    const rowIdentities = (bundle: typeof before) =>
      [...bundle.rows].map(([id, { effect, row }]) => [
        id,
        effect,
        row.owner.kind,
        row.owner.id,
        row.reads,
      ]);
    expect(nodes(after)).toEqual(nodes(before));
    expect(arrowIdentities(after)).toEqual(arrowIdentities(before));
    expect(rowIdentities(after)).toEqual(rowIdentities(before));
  });
});

it("marks spec revisions without presenting a rename as a topology change", () => {
  const built = build();
  const definition = modelFixture.constructs[treatment.id];
  if (!definition) throw new Error("Missing fixture construct");
  const after = {
    ...modelFixture,
    constructs: { ...modelFixture.constructs, [treatment.id]: { ...definition, name: "Exposure" } },
  };
  const overlay = placeComparisonOverlay(
    {
      changes: { constructs: { [treatment.id]: { name: "Exposure" } } },
      beforeDynamicalModelSpec: modelFixture,
      afterDynamicalModelSpec: after,
    },
    built,
    {
      nodes: [{ id: treatment.id, x: 0, y: 0, width: 100, height: 60 }],
      edges: [],
      width: 200,
      height: 100,
    },
  );
  expect(overlay.constructChanges.get(treatment.id)).toBe("revised");
  expect(overlay.addedNodes).toEqual([]);
  expect(overlay.addedEdges).toEqual([]);
  expect(overlay.marks).toEqual([
    expect.objectContaining({ title: "revised construct", detail: "Exposure" }),
  ]);
});
