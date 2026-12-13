import type { ConstructId, DynamicalModelSpec, Expression } from "@grassmoth/api-types";
import { dump } from "npyjs";
import { describe, expect, it } from "vitest";
import { decay, modelFixture, outcome, treatment } from "@/lib/__fixtures__/model";
import { authoredSnapshot, emptySnapshot, fittedSnapshot } from "@/lib/__fixtures__/snapshot";
import { modelDraws } from "@/lib/model-asset/model-draws";
import {
  glyphKey,
  modelSpecPlots,
  plotsForSelection,
  viewedSpecPlots,
} from "@/lib/model-asset/spec-plots";

const mechanism = "mechanism:input_product" as const;
const indicator = "indicator:reading" as const;
const theta = { kind: "coefficient", role: "weight", value: decay.id, construct_ids: [] } as const;
const literal = (value: number): Expression => ({ kind: "literal", value });
const state = (id: ConstructId): Expression => ({ kind: "state", construct_id: id });
const binary = (operator: "add" | "multiply", left: Expression, right: Expression): Expression => ({
  kind: "binary",
  operator,
  left,
  right,
});
const x = outcome.id;
const other = treatment.id;

function array(flat: readonly number[], shape: readonly number[]) {
  return { npy: new Uint8Array(dump([...flat], [...shape], { dtype: "f8" })) };
}

function model(): DynamicalModelSpec {
  const target = modelFixture.constructs[x];
  const parent = modelFixture.constructs[other];
  if (!target || !parent) throw new Error("Missing fixture constructs.");
  return {
    ...modelFixture,
    time: { ...modelFixture.time, step: "6h" },
    edges: {},
    constructs: {
      [x]: {
        ...target,
        coefficients: [
          { kind: "coefficient", role: "initial_mean", value: 2, construct_ids: [] },
          { kind: "coefficient", role: "initial_scale", value: 1, construct_ids: [] },
          { kind: "coefficient", role: "diffusion_scale", value: 3, construct_ids: [] },
        ],
        dynamics: {
          [mechanism]: {
            kind: "drift",
            expression: binary("multiply", theta, binary("add", state(x), state(other))),
          },
        },
        indicators: {
          [indicator]: {
            observation: {
              name: "reading",
              measurement: { dtype: "continuous" },
              aggregation: "mean",
              observation_window: null,
            },
            reasoning: { text: "Synthetic conditional law for the chart.", reference_urls: [] },
            construct_polarity: "positive",
            likelihood: {
              standardized: false,
              law: { distribution: "Normal", loc: state(x), scale: theta },
            },
          },
        },
      },
      [other]: {
        ...parent,
        coefficients: [
          { kind: "coefficient", role: "initial_mean", value: decay.id, construct_ids: [] },
          { kind: "coefficient", role: "initial_scale", value: 0, construct_ids: [] },
        ],
      },
    },
  };
}

function retainedModel(): DynamicalModelSpec {
  const base = model();
  const target = base.constructs[x];
  const obs = target?.indicators[indicator];
  const parameter = base.parameters[decay.id];
  if (!target || !obs || !parameter) throw new Error("Missing retained fixture.");
  const law = "distribution:00000000000000000007" as const;
  const element = "element:00000000000000000007" as const;
  return {
    ...base,
    constructs: {
      [x]: {
        ...target,
        distribution: law,
        coefficients: [
          { kind: "coefficient", role: "initial_mean", value: decay.id, construct_ids: [] },
          { kind: "coefficient", role: "initial_scale", value: 0, construct_ids: [] },
        ],
        dynamics: {
          [mechanism]: { kind: "drift", expression: binary("multiply", theta, state(x)) },
        },
        indicators: {
          [indicator]: {
            ...obs,
            likelihood: {
              standardized: false,
              law: {
                distribution: "Normal",
                loc: binary("add", binary("multiply", literal(2), state(x)), theta),
                scale: theta,
              },
            },
          },
        },
      },
    },
    parameters: {
      [decay.id]: { ...parameter, distribution: law, transform: { kind: "identity" } },
    },
    distributions: {
      [law]: {
        distribution: "MixtureSameFamily",
        params: {
          mixing_distribution: {
            distribution: "CategoricalProbs",
            params: { probs: array([1 / 3, 1 / 3, 1 / 3], [3]) },
          },
          component_distribution: {
            distribution: "Delta",
            params: { v: array([3, 2, 4, 2, 3, 6, 1, 6, 12], [3, 3]), event_dim: 1 },
          },
        },
      },
    },
    law_layouts: {
      [law]: {
        parameters: [[decay.id, [element]]],
        constructs: [x],
        time_points: [0, 1],
        time_origin: "2026-01-01T00:00:00Z",
        labels: { [element]: "theta" },
      },
    },
  };
}

function exogenousScheduleModel(
  input: ConstructId,
  edge: `edge:${string}`,
  edgeMechanism: `mechanism:${string}`,
): DynamicalModelSpec {
  const base = model();
  const target = base.constructs[x];
  if (!target) throw new Error("Missing fixture construct.");
  const path = "distribution:00000000000000000008" as const;
  return {
    ...base,
    constructs: {
      ...base.constructs,
      [input]: {
        ...target,
        name: "input",
        role: "exogenous",
        dynamics: {},
        coefficients: [],
        indicators: {},
        distribution: path,
      },
    },
    edges: {
      [edge]: {
        cause: input,
        effect: x,
        mechanisms: {
          [edgeMechanism]: {
            kind: "drift",
            expression: binary("multiply", literal(2), state(input)),
          },
        },
        reasoning: { text: "The input drives the state.", reference_urls: [] },
      },
    },
    distributions: {
      ...base.distributions,
      [path]: { distribution: "Delta", params: { v: { array: [48, 40, 45] }, event_dim: 1 } },
    },
    law_layouts: {
      [path]: {
        parameters: [],
        constructs: [input],
        time_points: [0, 1, 1.5],
        time_origin: "2026-01-01T00:00:00Z",
        labels: {},
      },
    },
  };
}

describe("authored state laws and functions", () => {
  it("uses the initial law's central range and the noise at the model step, including point masses", () => {
    const plots = modelSpecPlots(model());
    const initial = plots.glyphs.get(`${x}/initial`);
    const noise = plots.glyphs.get(`${x}/noise`);
    const point = plots.glyphs.get(`${other}/initial`);
    if (initial?.kind !== "distribution" || initial.law.shape.kind !== "plot") {
      throw new Error("Missing initial law.");
    }
    expect(initial.law.shape.value.domain[0]).toBeCloseTo(2 - 2.326347874);
    expect(initial.law.shape.value.domain[1]).toBeCloseTo(2 + 2.326347874);
    expect(initial.law.shape.value.curve.every((p) => p.value === p.min && p.min === p.max)).toBe(
      true,
    );
    expect(noise).toMatchObject({ law: { family: "Normal(0, 1.5)" } });
    if (point?.kind !== "distribution" || point.law.shape.kind !== "plot") {
      throw new Error("Missing point law.");
    }
    expect(point.law.shape.value.atoms).toEqual(point.law.shape.value.domain);
    expect(point.law.shape.value.curve).toEqual([]);
  });

  it("sweeps each read state separately with all other states and transformed coefficients on their original draw", () => {
    const spec = model();
    const term = modelSpecPlots(spec).glyphs.get(
      glyphKey({ kind: "construct", id: x, glyph: mechanism }),
    );
    if (term?.kind !== "response") throw new Error("Missing mechanism.");
    expect(term.slices.map((s) => s.input)).toEqual([x, other]);
    const draws = modelDraws(spec);
    for (const slice of term.slices) {
      if (slice.plot.kind !== "plot") throw new Error(slice.plot.reason);
      const p = slice.plot.value.points.at(-1);
      if (!p) throw new Error("Missing function endpoint.");
      const expected = Array.from({ length: draws.count }, (_, i) => {
        const inputs = draws.inputs(i, 0);
        const coefficient = inputs.parameter(decay.id);
        if (typeof coefficient !== "number") throw new Error("Expected scalar.");
        return coefficient * (p.x + inputs.state(slice.input === x ? other : x));
      });
      const median = -Math.log(0.5);
      const reference = median * (p.x + (slice.input === x ? median : 2));
      expect(p.value).toBeCloseTo(reference, 7);
      expect(p.min).toBeCloseTo(Math.min(...expected));
      expect(p.max).toBeCloseTo(Math.max(...expected));
    }
  });

  it("keeps the conditional noise and uncertainty about its width separate from the expected reading", () => {
    const spec = model();
    const plots = modelSpecPlots(spec);
    const node = plots.glyphs.get(indicator);
    const reading = plots.glyphs.get(`${indicator}/response`);
    if (reading?.kind !== "response") throw new Error("Missing reading.");
    const slice = reading.slices[0]?.plot;
    if (slice?.kind !== "plot") throw new Error("Missing reading curve.");
    const p = slice.value.points[0];
    if (!p) throw new Error("Missing endpoint.");
    expect([p.min, p.max, p.value]).toEqual([p.x, p.x, p.x]);
    expect(reading.uses).toEqual([]);
    if (node?.kind !== "distribution" || node.law.shape.kind !== "plot") {
      throw new Error("Missing reading distribution.");
    }
    expect(node.law.label).toBe("At outcome = 2");
    expect(node.law.shape.value.curve.some((q) => q.min < q.max)).toBe(true);
    expect(node.uses.map((u) => u.parameterId)).toEqual([decay.id]);
    // Trivial identity y = x reading response is omitted from indicator detail plots.
    expect(
      plotsForSelection(plots, { kind: "indicator", id: indicator }).map((g) => g.kind),
    ).toEqual(["distribution"]);
  });

  it("gives a zero-centred weight a flat reference across a nonzero range of slopes", () => {
    const spec = model();
    const key = decay.distribution;
    const parameter = spec.parameters[decay.id];
    if (!key || !parameter) throw new Error("Missing weight fixture.");
    const zero = {
      ...spec,
      parameters: {
        ...spec.parameters,
        [decay.id]: { ...parameter, transform: { kind: "identity" as const } },
      },
      distributions: {
        ...spec.distributions,
        [key]: { distribution: "Normal", params: { loc: 0, scale: 0.04 } },
      },
    };
    const term = modelSpecPlots(zero).glyphs.get(
      glyphKey({ kind: "construct", id: x, glyph: mechanism }),
    );
    if (term?.kind !== "response") throw new Error("Missing mechanism.");
    const slice = term.slices[0]?.plot;
    if (slice?.kind !== "plot") throw new Error("Missing reference.");
    expect(slice.value.points.every((p) => p.value === 0)).toBe(true);
    expect(slice.value.points.some((p) => p.min < 0 && p.max > 0)).toBe(true);
  });

  it("uses discrete conditional mass at the labelled initial centre", () => {
    const spec = model();
    const target = spec.constructs[x];
    const obs = target?.indicators[indicator];
    if (!target || !obs) throw new Error("Missing observation.");
    const count: DynamicalModelSpec = {
      ...spec,
      constructs: {
        ...spec.constructs,
        [x]: {
          ...target,
          indicators: {
            [indicator]: {
              ...obs,
              likelihood: {
                standardized: false,
                law: {
                  distribution: "NegativeBinomial2",
                  mean: state(x),
                  concentration: { kind: "literal", value: 1 },
                },
              },
            },
          },
        },
      },
    };
    const node = modelSpecPlots(count).glyphs.get(indicator);
    if (node?.kind !== "distribution" || node.law.shape.kind !== "plot") {
      throw new Error("Missing mass plot.");
    }
    expect(node.law.family).toBe("NegativeBinomial2 · concentration 1");
    expect(node.law.label).toBe("At outcome = 2");
    const { binWidth, curve } = node.law.shape.value;
    expect(binWidth).toBe(1);
    expect(curve[0]).toMatchObject({ x: 0, value: 1 });
    expect(curve[1]?.value).toBeCloseTo(2 / 3);
    expect(curve.every((p) => p.min === p.max)).toBe(true);
  });

  it("projects retained joint posteriors across trajectories, pointwise-median curves, and indicators", () => {
    const plots = modelSpecPlots(retainedModel());
    expect(plots.trajectories.get(x)).toMatchObject({
      kind: "paths",
      retained: true,
      times: [0, 1],
      timeOrigin: "2026-01-01T00:00:00Z",
      rows: [
        [2, 4],
        [3, 6],
        [6, 12],
      ],
    });
    const term = plots.glyphs.get(glyphKey({ kind: "construct", id: x, glyph: mechanism }));
    if (term?.kind !== "response" || term.slices[0]?.plot.kind !== "plot") {
      throw new Error("Missing retained mechanism.");
    }
    expect(term.retained).toBe(true);
    expect(term.output).toMatchObject({ kind: "samples", retained: true, values: [6, 6, 6] });
    const { axis, points } = term.slices[0].plot.value;
    expect(axis?.domain).toEqual([2, 12]);
    expect(points[0]).toEqual({ x: 2, value: 4, min: 2, max: 6 });
    expect(points.at(-1)).toEqual({ x: 12, value: 24, min: 12, max: 36 });
    expect(points.every((p) => Math.abs(p.value - 2 * p.x) < 1e-12)).toBe(true);
    const node = plots.glyphs.get(indicator);
    if (node?.kind !== "distribution" || node.law.shape.kind !== "plot") {
      throw new Error("Missing retained reading law.");
    }
    expect(node.retained).toBe(true);
    expect(node.law.retained).toBe(true);
    expect(node.law.label).toBe("At outcome = 3");
    expect(node.law.shape.value.curve.some((p) => p.min < p.max)).toBe(true);
    const reading = plots.glyphs.get(`${indicator}/response`);
    if (reading?.kind !== "response" || reading.slices[0]?.plot.kind !== "plot") {
      throw new Error("Missing retained reading response.");
    }
    expect(reading.retained).toBe(true);
    expect(reading.output).toMatchObject({ kind: "samples", retained: true, values: [7, 8, 13] });
    expect(reading.slices[0].plot.value.axis?.domain).toEqual([2, 12]);
    // Non-trivial expected reading (2x + theta) stays paired with its distribution in Details.
    expect(
      plotsForSelection(plots, { kind: "indicator", id: indicator }).map((g) => g.kind),
    ).toEqual(["distribution", "response"]);
  });

  it("holds an exogenous schedule as steps across the model window and grounds edge readers on day zero", () => {
    const input: ConstructId = "construct:00000000000000000008";
    const edge = "edge:00000000000000000008" as const;
    const edgeMechanism = "mechanism:00000000000000000008" as const;
    const plots = modelSpecPlots(exogenousScheduleModel(input, edge, edgeMechanism));
    expect(plots.trajectories.get(input)).toMatchObject({
      kind: "paths",
      times: [0, 1, 1, 1.5, 1.5, 2],
      rows: [[48, 48, 40, 40, 45, 45]],
      retained: false,
    });
    expect(plots.trajectories.get(x)).toBeUndefined();
    const driven = plots.glyphs.get(glyphKey({ kind: "edge", id: edge, glyph: edgeMechanism }));
    if (driven?.kind !== "response" || driven.slices[0]?.plot.kind !== "plot") {
      throw new Error("Missing exogenous edge glyph.");
    }
    expect(driven.retained).toBe(false);
    expect(driven.slices[0].plot.value.axis?.domain).toEqual([40, 48]);
    expect(driven.slices[0].plot.value.axis?.given).toEqual([48]);
    if (driven.output?.kind !== "samples") throw new Error("Missing exogenous edge samples.");
    expect(driven.output.retained).toBe(false);
    expect([...new Set(driven.output.values)]).toEqual([96]);
  });

  it("projects spec plots for any snapshot with a model and returns null without one", () => {
    expect(viewedSpecPlots(emptySnapshot)).toBeNull();
    expect(viewedSpecPlots(authoredSnapshot)).toBe(modelSpecPlots(modelFixture));
    expect(viewedSpecPlots(fittedSnapshot)).toBe(modelSpecPlots(modelFixture));
  });
});
