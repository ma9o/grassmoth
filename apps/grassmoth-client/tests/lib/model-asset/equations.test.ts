import type {
  BinaryOperator,
  CoefficientRole,
  DynamicalModelSpec,
  Expression,
  ObservationLawSpec,
  ParameterId,
} from "@grassmoth/api-types";
import { describe, expect, it } from "vitest";
import { fixtureValue } from "@/components/__fixtures__/fixture-value";
import {
  baseline,
  decay,
  diffusion,
  modelFixture,
  outcome,
  treatment,
} from "@/lib/__fixtures__/model";
import { indexModel } from "@/lib/model-asset/entities";
import {
  coefficientLine,
  type Equation,
  type EquationToken,
  mechanismEquation,
  numberParts,
  readingLine,
} from "@/lib/model-asset/equations";
import { parameterLaw, stateLaw } from "@/lib/model-asset/laws";

const x: Expression = { kind: "state", construct_id: outcome.id };
const u: Expression = { kind: "state", construct_id: treatment.id };
const literal = (value: number): Expression => ({ kind: "literal", value });
const binary = (operator: BinaryOperator, left: Expression, right: Expression): Expression => ({
  kind: "binary",
  operator,
  left,
  right,
});
const coefficient = (role: CoefficientRole, value: number | ParameterId | null): Expression => ({
  kind: "coefficient",
  role,
  value,
  construct_ids: [],
});
const quarter = binary("multiply", literal(0.25), u);
const reading = fixtureValue(outcome.indicators[0]).observation.id;

function tokenText(token: EquationToken): string {
  switch (token.kind) {
    case "symbol":
    case "word": {
      return token.text.replaceAll(/\s/gu, " ");
    }
    case "number": {
      const { mantissa, exponent } = numberParts(token.value);
      return exponent === null ? mantissa : `${mantissa}e${exponent}`;
    }
    case "state": {
      return token.construct.name;
    }
    case "parameter": {
      return token.parameter.name;
    }
    case "unassigned": {
      return `?${token.role}`;
    }
    case "superscript": {
      return `^${token.tokens.map((part) => tokenText(part)).join("")}`;
    }
  }
}

/** An equation as plain text, one space between the phrases a line keeps whole. */
function text(equation: Equation): string {
  return equation.map((phrase) => phrase.map((token) => tokenText(token)).join("")).join(" ");
}

type Definition = NonNullable<DynamicalModelSpec["constructs"][typeof outcome.id]>;

function revised(
  id: typeof outcome.id,
  change: Partial<Definition>,
  model = modelFixture,
): DynamicalModelSpec {
  return {
    ...model,
    constructs: {
      ...model.constructs,
      [id]: { ...fixtureValue(model.constructs[id]), ...change },
    },
  };
}

function drift(expression: Expression, afterPlus = false, model = modelFixture): string {
  const entities = indexModel(model);
  const target = fixtureValue(entities.constructById.get(outcome.id));
  return text(
    mechanismEquation(
      entities,
      { id: "mechanism:0", kind: "drift", expression },
      target,
      afterPlus,
    ),
  );
}

function measurement(value: ObservationLawSpec, model: DynamicalModelSpec, split: boolean) {
  const definition = fixtureValue(model.constructs[outcome.id]);
  const indicators = {
    [reading]: {
      ...fixtureValue(definition.indicators[reading]),
      likelihood: { law: value, standardized: false },
    },
  };
  const entities = indexModel(revised(outcome.id, { indicators }, model));
  return readingLine(entities, fixtureValue(entities.indicatorById.get(reading)), split);
}

function law(value: ObservationLawSpec, model = modelFixture): string {
  return text(fixtureValue(measurement(value, model, false).law));
}

describe("authored equations", () => {
  it("typesets mechanisms, coefficients with optional partners, and unassigned readings directly", () => {
    const entities = indexModel(modelFixture);
    const effect = fixtureValue(entities.constructById.get(outcome.id));
    expect(text(mechanismEquation(entities, fixtureValue(effect.dynamics[0]), effect))).toBe(
      "(−log(outcome_persistence) / 1 d) · (0 − outcome)",
    );
    expect(
      text(
        mechanismEquation(
          entities,
          {
            id: "mechanism:00000000000000000009",
            kind: "drift",
            expression: binary("multiply", u, x),
          },
          effect,
        ),
      ),
    ).toBe("treatment · outcome");

    const diffusionLine = coefficientLine(entities, fixtureValue(effect.coefficients[0]));
    expect(diffusionLine.operand.role).toBe("diffusion_scale");
    expect(diffusionLine.partner).toBeNull();
    expect(text(diffusionLine.equation)).toBe("outcome_diffusion");

    const correlationLine = coefficientLine(entities, {
      kind: "coefficient",
      role: "initial_correlation",
      value: 0.5,
      construct_ids: [treatment.id],
    });
    expect(correlationLine.partner?.id).toBe(treatment.id);
    expect(text(correlationLine.equation)).toBe("0.5");

    const unassigned = readingLine(
      entities,
      fixtureValue(entities.indicatorById.get(reading)),
      true,
    );
    expect(unassigned).toMatchObject({ expected: null, law: null });
  });

  it("typesets the saved tree without regrouping, simplifying or evaluating it", () => {
    const offset = binary("subtract", x, coefficient("center", 40));
    // The restoring force as its constructor builds it, then a signed term after a plus sign.
    expect(
      drift(
        binary(
          "subtract",
          binary("multiply", binary("multiply", literal(-1), coefficient("decay", 0.5)), offset),
          binary("multiply", coefficient("quartic", 0), binary("power", offset, literal(3))),
        ),
      ),
    ).toBe("−0.5 · (outcome − 40) − 0 · (outcome − 40)^3");
    expect(drift(binary("multiply", literal(-1), x))).toBe("−outcome");
    expect(drift(binary("multiply", literal(-1), x), true)).toBe("(−outcome)");

    const grouping: readonly (readonly [Expression, string])[] = [
      [binary("subtract", x, binary("add", u, literal(1))), "outcome − (treatment + 1)"],
      [binary("add", binary("subtract", x, u), literal(1)), "outcome − treatment + 1"],
      [binary("multiply", x, binary("multiply", u, literal(2))), "outcome · (treatment · 2)"],
      [binary("multiply", binary("multiply", x, u), literal(2)), "outcome · treatment · 2"],
      [binary("multiply", binary("divide", x, u), literal(2)), "(outcome / treatment) · 2"],
      [
        binary("divide", binary("multiply", x, u), binary("multiply", literal(2), x)),
        "outcome · treatment / (2 · outcome)",
      ],
      [binary("power", binary("multiply", literal(-1), x), u), "(−outcome)^treatment"],
      [binary("add", x, literal(-2)), "outcome + (−2)"],
      [binary("maximum", x, literal(1e-12)), "max(outcome, 1e−12)"],
      [
        { kind: "call", function: "sigmoid", arguments: [binary("add", x, u)] },
        "logistic(outcome + treatment)",
      ],
    ];
    for (const [expression, expected] of grouping) expect(drift(expression)).toBe(expected);
    expect(law({ distribution: "Delta", v: coefficient("loading", null) })).toBe(
      "Delta(v = ?loading)",
    );
    for (const transform of [
      { kind: "identity" },
      { kind: "initial_state_correlation" },
      { kind: "dt_persistence_to_ct_decay", interval_days: 1 },
      { kind: "dt_effect_to_ct_rate", interval_days: "model_clock" },
    ] as const) {
      const model = {
        ...modelFixture,
        parameters: {
          ...modelFixture.parameters,
          [decay.id]: { ...fixtureValue(modelFixture.parameters[decay.id]), transform },
        },
      };
      expect(law({ distribution: "Delta", v: coefficient("decay", decay.id) }, model)).toBe(
        {
          identity: "Delta(v = outcome_persistence)",
          initial_state_correlation: "Delta(v = outcome_persistence)",
          dt_persistence_to_ct_decay: "Delta(v = −log(outcome_persistence) / 1 d)",
          dt_effect_to_ct_rate: "Delta(v = outcome_persistence / model clock tick)",
        }[transform.kind],
      );
    }
  });

  it("separates the expected reading from its law, including the StudentT fixed-df split and condition", () => {
    const count = measurement(
      {
        distribution: "NegativeBinomial2",
        mean: quarter,
        concentration: coefficient("dispersion", diffusion.id),
      },
      modelFixture,
      true,
    );
    expect(text(fixtureValue(count.expected))).toBe("0.25 · treatment");
    expect(text(fixtureValue(count.law))).toBe(
      "NegativeBinomial2(mean = expected reading, concentration = outcome_diffusion)",
    );

    const fixedStudent = measurement(
      { distribution: "StudentT", loc: quarter, df: literal(4), scale: literal(2) },
      modelFixture,
      true,
    );
    expect(text(fixtureValue(fixedStudent.expected))).toBe("0.25 · treatment");
    expect(text(fixtureValue(fixedStudent.law))).toBe(
      "StudentT(df = 4, loc = expected reading, scale = 2)",
    );

    const heavyStudent = measurement(
      { distribution: "StudentT", loc: quarter, df: literal(1), scale: literal(2) },
      modelFixture,
      true,
    );
    expect(text(fixtureValue(heavyStudent.expected))).toBe(
      "0.25 · treatment if 1 > 1, undefined otherwise",
    );
    expect(text(fixtureValue(heavyStudent.law))).toBe(
      "StudentT(df = 1, loc = 0.25 · treatment, scale = 2)",
    );

    const randomDfStudent = measurement(
      {
        distribution: "StudentT",
        loc: quarter,
        df: coefficient("degrees_of_freedom", diffusion.id),
        scale: literal(2),
      },
      modelFixture,
      true,
    );
    expect(text(fixtureValue(randomDfStudent.expected))).toBe(
      "0.25 · treatment if outcome_diffusion > 1, undefined otherwise",
    );
    expect(text(fixtureValue(randomDfStudent.law))).toBe(
      "StudentT(df = outcome_diffusion, loc = 0.25 · treatment, scale = 2)",
    );
  });

  it("typesets every native observation family and follows construct identity after renaming", () => {
    const scale = literal(2);
    const laws = {
      Delta: { distribution: "Delta", v: quarter },
      Normal: { distribution: "Normal", loc: quarter, scale },
      StudentT: { distribution: "StudentT", df: scale, loc: quarter, scale },
      Poisson: { distribution: "Poisson", rate: quarter },
      Gamma: { distribution: "Gamma", concentration: scale, rate: quarter },
      BernoulliLogits: { distribution: "BernoulliLogits", logits: quarter },
      BernoulliProbs: { distribution: "BernoulliProbs", probs: quarter },
      NegativeBinomial2: { distribution: "NegativeBinomial2", mean: quarter, concentration: scale },
      Beta: { distribution: "Beta", concentration1: quarter, concentration0: scale },
      OrderedLogistic: { distribution: "OrderedLogistic", predictor: quarter, cutpoints: scale },
      Categorical: { distribution: "Categorical", logits: quarter },
    } satisfies Record<ObservationLawSpec["distribution"], ObservationLawSpec>;
    const renamed = revised(treatment.id, { name: "renamed" });
    for (const value of Object.values(laws)) {
      const typeset = law(value, renamed);
      expect(typeset.startsWith(`${value.distribution}(`)).toBe(true);
      expect(typeset).toContain("0.25 · renamed");
    }
    expect(law(laws.StudentT)).toBe("StudentT(df = 2, loc = 0.25 · treatment, scale = 2)");
  });

  it("keeps potentials symbolic and classifies state and parameter laws directly", () => {
    const path = "distribution:00000000000000000009";
    const model: DynamicalModelSpec = {
      ...revised(
        treatment.id,
        { distribution: path },
        revised(baseline.id, {
          role: "exogenous",
          temporal_status: "time_varying",
          distribution: path,
        }),
      ),
      parameters: {
        ...modelFixture.parameters,
        [decay.id]: { ...fixtureValue(modelFixture.parameters[decay.id]), distribution: null },
      },
      distributions: {
        ...modelFixture.distributions,
        [path]: { distribution: "Delta", params: { v: { array: [48, 40] }, event_dim: 1 } },
      },
      law_layouts: {
        [path]: {
          parameters: [],
          constructs: [baseline.id],
          time_points: [0, 300],
          time_origin: "1936-01-01T00:00:00Z",
          labels: {},
        },
        "distribution:00000000000000000002": {
          parameters: [[diffusion.id, []]],
          constructs: [],
          time_points: [],
          time_origin: "relative",
          labels: {},
        },
      },
    };
    const entities = indexModel(model);
    const potential = {
      id: "mechanism:00000000000000000001" as const,
      kind: "potential" as const,
      expression: binary("multiply", coefficient("decay", decay.id), x),
    };
    const effect = fixtureValue(entities.constructById.get(outcome.id));
    expect(text(mechanismEquation(entities, potential, effect))).toBe(
      "−∂/∂outcome [(−log(outcome_persistence) / 1 d) · outcome]",
    );
    expect(text(mechanismEquation(entities, potential, effect, true))).toBe(
      "(−∂/∂outcome [(−log(outcome_persistence) / 1 d) · outcome])",
    );

    expect(stateLaw(model, fixtureValue(entities.constructById.get(baseline.id)))).toEqual({
      kind: "path",
      points: [
        { time: 0, value: 48 },
        { time: 300, value: 40 },
      ],
      timeOrigin: "1936-01-01T00:00:00Z",
    });
    expect(stateLaw(model, fixtureValue(entities.constructById.get(treatment.id)))).toEqual({
      kind: "law",
      law: model.distributions[path],
    });
    expect(stateLaw(model, effect)).toBeNull();

    expect(parameterLaw(modelFixture, decay)).toEqual({
      kind: "scalar",
      law: modelFixture.distributions["distribution:00000000000000000001"],
    });
    expect(parameterLaw(model, fixtureValue(entities.parameterById.get(diffusion.id)))).toEqual({
      kind: "joint",
      law: model.distributions["distribution:00000000000000000002"],
    });
    expect(parameterLaw(model, fixtureValue(entities.parameterById.get(decay.id)))).toEqual({
      kind: "unassigned",
    });
  });
});
