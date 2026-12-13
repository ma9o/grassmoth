import type {
  CoefficientExpression,
  ConstructId,
  DynamicalModelSpec,
  Expression,
  ModelSnapshot,
  SimulationReport,
} from "@grassmoth/api-types";
import { dump } from "npyjs";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { LayeredCausalGraph } from "@/components/dag/layered/layered-causal-graph";
import { NodeEquations } from "@/components/model/node-equations";
import {
  baseline as baselineConstruct,
  treatment as dose,
  modelFixture,
  outcome as symptoms,
} from "@/lib/__fixtures__/model";
import { authoredSnapshot, fittedSnapshot } from "@/lib/__fixtures__/snapshot";
import { buildLayeredCausalGraph } from "@/lib/dag/build-layered-causal-graph";
import { specLayout } from "@/lib/dag/spec-layout";
import { presentEntries } from "@/lib/model-accessors";
import { indexModel } from "@/lib/model-asset/entities";
import type { SimulationPathsView } from "@/lib/model-asset/result-values";
import type { EntitySelection } from "@/lib/model-asset/selection";
import { modelSpecPlots } from "@/lib/model-asset/spec-plots";
import { formatModelDate } from "@/lib/utils/format";

const indexed = indexModel(fittedSnapshot.dynamical_model_spec);
const buffer = { npy: new Uint8Array(dump([], [0], { dtype: "f8" })) };
const emptyArm = { latent_paths: buffer, observations: buffer };
const series = (label: string, values: readonly number[]) => ({
  label,
  levels: null,
  action: [{ draw: 0, values }],
  reference: [],
  frame: [0, 10] as const,
});

const report: SimulationReport = {
  evidence: {
    draws: 1,
    seed: 0,
    state_ids: [dose.id, symptoms.id],
    parameter_draws: {},
    arms: {
      kind: "paired",
      causal: {
        kind: "not_evaluated",
        code: "causal_effect",
        subject: "causal_effect",
        reason: "CAUSAL_EVALUATION_FAILED",
        detail: "This fixture covers intervention rendering.",
      },
      action: emptyArm,
      reference: emptyArm,
    },
    observation_layout: {
      variables: [],
      support_start_times: buffer,
      support_end_times: buffer,
      mask: buffer,
    },
    time_origin: "2026-01-01T00:00:00Z",
    times: [0, 1, 2, 3, 4, 5, 6, 7],
    assignments: [
      { target: dose.id, time: 1, value: 10 },
      { target: dose.id, time: 3, value: 5 },
      { target: dose.id, time: 6, value: 0 },
    ],
  },
  summary: {
    state_frames: {},
    indicator_frames: {},
    action_category_probabilities: {},
    reference_category_probabilities: {},
  },
  law: { kind: "authored", interpretation: "prior_predictive" },
  findings: [],
};
const paths: SimulationPathsView = {
  action_category_probabilities: {},
  reference_category_probabilities: {},
  times: report.evidence.times,
  time_origin: report.evidence.time_origin,
  total_draws: 1,
  start: 0,
  count: 1,
  states: { [dose.id]: series(dose.name, [9, 10, 9, 5, 6, 4, 0, 1]) },
  indicators: {},
  effect: null,
};

const renderGraph = (props: Partial<Parameters<typeof LayeredCausalGraph>[0]> = {}) =>
  renderToStaticMarkup(
    createElement(LayeredCausalGraph, {
      modelSnapshot: fittedSnapshot,
      entities: indexed,
      selection: null,
      onSelect: () => undefined,
      ...props,
    }),
  );

const arrows = (markup: string) => markup.match(/<path\b[^>]*marker-end=[^>]*>/g) ?? [];

interface Connection {
  readonly source: string;
  readonly target: string;
  readonly dashed: boolean;
  readonly path: string;
}

function specConnections(markup: string): readonly Connection[] {
  return [
    ...markup.matchAll(
      /<g\b[^>]*data-source="([^"]+)"[^>]*data-target="([^"]+)"[^>]*>.*?(<path\b[^>]*marker-end=[^>]*>)/g,
    ),
  ].map(([, source, target, path]) => ({
    source: source ?? "",
    target: target ?? "",
    dashed: path?.includes("stroke-dasharray") ?? false,
    path: path ?? "",
  }));
}

const connectionRoutes = (list: readonly Connection[]) =>
  list.map(({ source, target, dashed }) => ({ source, target, dashed }));

const causalConnections = (list: readonly Connection[]) =>
  list.filter(
    ({ source, target }) => !source.includes("indicator:") && !target.includes("indicator:"),
  );

const selectableGraphLabels = (markup: string) =>
  [...markup.matchAll(/<g\b(?=[^>]*role="button")[^>]*aria-label="([^"]+)"/g)].map(
    (match) => match[1],
  );

const readState = (id: ConstructId): Expression => ({ kind: "state", construct_id: id });
const addExpressions = (left: Expression, right: Expression): Expression => ({
  kind: "binary",
  operator: "add",
  left,
  right,
});

describe("dated intervention overlay", () => {
  it("preserves the model's arrows and their styling", () => {
    const baselineMarkup = renderGraph();
    const baseline = arrows(baselineMarkup);
    const baselineConnections = specConnections(baselineMarkup);
    // Two structural edges, one mechanism output, two carry arrows, and four measurement links.
    expect(baseline).toHaveLength(9);
    expect(baselineConnections).toHaveLength(9);
    // Only carry arrows leave their time slice, dashed.
    expect(baseline.filter((arrow) => arrow.includes("stroke-dasharray"))).toHaveLength(2);
    expect(arrows(renderGraph({ simulation: report }))).toEqual(baseline);
    const simulatedConnections = specConnections(
      renderGraph({ simulation: report, simulationPaths: paths }),
    );
    expect(connectionRoutes(simulatedConnections)).toEqual(connectionRoutes(baselineConnections));
    expect(causalConnections(simulatedConnections)).toEqual(causalConnections(baselineConnections));
  });

  it("shows every dated assignment without implying a continuously fixed value", () => {
    const markup = renderGraph({ simulation: report, simulationPaths: paths });
    expect(markup.match(/>3 assignments</g)).toHaveLength(1);
    for (const event of report.evidence.assignments) {
      expect(markup).toContain(
        `aria-label="${formatModelDate(event.time, report.evidence.time_origin)} (day ${event.time}): set to ${event.value}"`,
      );
    }
    expect(markup).not.toContain("do(");
    expect(markup).not.toContain("Cut by intervention");
  });
});

function renderEquations(selection: EntitySelection, model: DynamicalModelSpec = modelFixture) {
  return renderToStaticMarkup(
    createElement(NodeEquations, {
      model,
      entities: model === modelFixture ? indexed : indexModel(model),
      selection,
    }),
  );
}

function exogenousFixtureModel(): DynamicalModelSpec {
  const source = modelFixture.constructs[baselineConstruct.id];
  const reading = modelFixture.constructs[dose.id]?.indicators["indicator:00000000000000000001"];
  if (!source || !reading) throw new Error("Missing exogenous fixture.");
  const schedule = "distribution:00000000000000000009";
  const indicator = {
    ...reading,
    observation: { ...reading.observation, name: "baseline_reading" },
  };
  const v = { npy: new Uint8Array(dump([1, 2], [2], { dtype: "f8" })) };
  return {
    ...modelFixture,
    constructs: {
      ...modelFixture.constructs,
      [baselineConstruct.id]: {
        ...source,
        role: "exogenous",
        distribution: schedule,
        indicators: { "indicator:00000000000000000009": indicator },
      },
    },
    distributions: {
      ...modelFixture.distributions,
      [schedule]: { distribution: "Delta", params: { v } },
    },
    law_layouts: {
      ...modelFixture.law_layouts,
      [schedule]: {
        parameters: [],
        constructs: [baselineConstruct.id],
        time_points: [0, 1],
        time_origin: "relative",
        labels: {},
      },
    },
  };
}

describe("authored mechanism boxes", () => {
  it("shows only the selected node’s equations, splitting endogenous terms and keeping exogenous readings inline", () => {
    const state = { kind: "construct", id: symptoms.id } as const;
    const mechanism = symptoms.dynamics[0];
    const reading = symptoms.indicators[0];
    if (!mechanism || !reading) throw new Error("Missing mechanism or reading fixture.");
    const stateText = renderEquations(state);
    expect(stateText).toContain("diffusion scale");
    expect(stateText).toContain("HalfNormal");
    expect(stateText).not.toContain("outcome persistence");
    expect(stateText).not.toContain("outcome reading");
    const term = renderEquations({ ...state, glyph: mechanism.id });
    expect(term).toContain("drift term for outcome");
    expect(term).toContain("outcome persistence");
    expect(term).not.toContain("diffusion scale");
    expect(term).not.toContain('role="button"');
    const indicator = { kind: "indicator", id: reading.observation.id } as const;
    const response = renderEquations({ ...indicator, glyph: "response" });
    expect(response).toContain("Expected reading for outcome reading");
    expect(response).not.toContain("treatment reading");
    const indicatorText = renderEquations(indicator);
    expect(indicatorText).toContain("outcome reading");
    expect(indicatorText).not.toContain("Expected reading");
    const exogenousText = renderEquations(
      { kind: "construct", id: baselineConstruct.id },
      exogenousFixtureModel(),
    );
    expect(exogenousText).toContain("from day 0");
    expect(exogenousText).toContain("from day 1");
    expect(exogenousText).toContain("baseline reading");
    expect(exogenousText).not.toContain("outcome reading");
  });

  it("renders split-node mechanism, expected-reading, and indicator boxes across actions", () => {
    const expectedLabels = [
      ...indexed.constructs.map((construct) => construct.name),
      "Mechanism 00000000000000000001",
      "Expected reading for treatment reading",
      "Expected reading for outcome reading",
      "treatment reading reading distribution",
      "outcome reading reading distribution",
      "baseline → treatment",
      "treatment → outcome",
    ].toSorted();
    for (const step of ["edit_model", "fit"] as const) {
      expect(selectableGraphLabels(renderGraph({ step })).toSorted()).toEqual(expectedLabels);
    }
    const profile = { n_obs: 12, min: 0, q25: 2, q50: 5, q75: 8, max: 10, mean: 5 };
    const preparedSnapshot: ModelSnapshot = {
      ...fittedSnapshot,
      profile: {
        findings: [],
        indicators: { "indicator:00000000000000000001": { profile, findings: [] } },
      },
    };
    const preparedMarkup = renderGraph({ step: "prepare_data", modelSnapshot: preparedSnapshot });
    expect(selectableGraphLabels(preparedMarkup).toSorted()).toEqual(expectedLabels);
    expect(preparedMarkup).toContain("Prepared · n = 12");
    const simulatedMarkup = renderGraph({
      step: "simulate",
      simulation: report,
      simulationPaths: {
        ...paths,
        indicators: {
          "indicator:00000000000000000001": series("treatment_reading", [1, 2, 3, 4, 5, 6, 7, 8]),
        },
      },
    });
    expect(selectableGraphLabels(simulatedMarkup).toSorted()).toEqual(expectedLabels);
    expect(simulatedMarkup).toContain("Simulated readings");
  });

  it("places one shared known input above its first effect and keeps every reading below its state", () => {
    const source = modelFixture.constructs[baselineConstruct.id];
    const state = modelFixture.constructs[dose.id];
    const effect = modelFixture.constructs[symptoms.id];
    const reading = state?.indicators["indicator:00000000000000000001"];
    if (!source || !state || !effect || !reading) throw new Error("Missing layout fixture.");
    const input = { kind: "state" as const, construct_id: baselineConstruct.id };
    const name = "a long indicator name that spans several lines";
    const spec: DynamicalModelSpec = {
      ...modelFixture,
      constructs: {
        [baselineConstruct.id]: {
          ...source,
          role: "exogenous",
          indicators: { "indicator:known": reading },
        },
        [dose.id]: {
          ...state,
          dynamics: { "mechanism:first": { kind: "drift", expression: input } },
          indicators: Object.fromEntries(
            ["one", "two", "three"].map((id) => [
              `indicator:${id}`,
              { ...reading, observation: { ...reading.observation, name } },
            ]),
          ),
        },
        [symptoms.id]: {
          ...effect,
          dynamics: { "mechanism:second": { kind: "drift", expression: input } },
        },
      },
    };
    const { constructs, edges } = indexModel(spec);
    const bundle = buildLayeredCausalGraph(constructs, edges, symptoms.id);
    const graph = specLayout(bundle, modelSpecPlots(spec), edges);
    const known = graph.nodes.filter((n) => n.id === baselineConstruct.id);
    const first = graph.nodes.find((n) => n.id === dose.id);
    if (!first || !known[0]) throw new Error("Missing state or known input.");
    expect(known).toHaveLength(1);
    expect(known[0].x).toBe(first.x);
    expect(known[0].y + known[0].height).toBeLessThan(first.y);
    expect(
      graph.links.filter((l) => l.source === baselineConstruct.id).map((l) => l.target),
    ).toEqual(["mechanism:first", "mechanism:second"]);
    expect(graph.indicators.has(baselineConstruct.id)).toBe(false);
    const boxes = graph.indicators.get(dose.id) ?? [];
    expect(boxes).toHaveLength(3);
    let bottom = first.height;
    for (const box of boxes) {
      expect(box.y).toBeGreaterThan(bottom);
      expect(box.x).toBeGreaterThan(0);
      expect(box.width).toBeLessThan(first.width);
      expect(box.name.join(" ")).toBe(name);
      const fn = graph.functions.find((f) => f.glyph === box.response);
      if (!fn) throw new Error("Missing reading function.");
      expect(fn.y).toBeGreaterThan(first.y + first.height);
      expect(fn.x + fn.width).toBeLessThan(first.x + box.x);
      expect(graph.links.filter((l) => l.source === fn.id).map((l) => l.target)).toEqual([
        box.distribution.selection.id,
      ]);
      bottom = box.y + box.height;
    }
  });

  it("connects all read states to one function and draws one output into the effect", () => {
    const initial: readonly CoefficientExpression[] = [
      { kind: "coefficient", role: "initial_mean", value: 0, construct_ids: [] },
      { kind: "coefficient", role: "initial_scale", value: 1, construct_ids: [] },
    ];
    const expression = addExpressions(
      readState(baselineConstruct.id),
      addExpressions(readState(dose.id), readState(symptoms.id)),
    );
    const spec: DynamicalModelSpec = {
      ...modelFixture,
      constructs: Object.fromEntries(
        presentEntries(modelFixture.constructs).map(([id, construct]) => [
          id,
          {
            ...construct,
            coefficients: initial,
            indicators: {},
            dynamics:
              id === symptoms.id ? { "mechanism:combined": { kind: "drift", expression } } : {},
          },
        ]),
      ),
    };
    const markup = renderGraph({
      modelSnapshot: { ...authoredSnapshot, dynamical_model_spec: spec },
      entities: indexModel(spec),
      step: "edit_model",
    });
    for (const id of [baselineConstruct.id, dose.id, symptoms.id]) {
      expect(markup).toContain(`data-source="${id}" data-target="mechanism:combined"`);
    }
    expect(selectableGraphLabels(markup).toSorted()).toEqual(
      [
        ...indexModel(spec).constructs.map((construct) => construct.name),
        "Mechanism combined",
        "baseline → treatment",
      ].toSorted(),
    );
    expect(markup.match(/data-source="mechanism:combined"/g)).toHaveLength(1);
    expect(markup).toContain(`data-source="mechanism:combined" data-target="${symptoms.id}"`);
    expect(markup.match(/data-function-id="mechanism:combined"/g)).toHaveLength(1);
    expect(markup.match(/aria-label="Function of [^"]+"/g)).toEqual([
      'aria-label="Function of baseline"',
      'aria-label="Function of treatment"',
      'aria-label="Function of outcome"',
    ]);
  });
});
