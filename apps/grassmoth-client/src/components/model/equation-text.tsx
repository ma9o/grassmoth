import { Fragment, type ReactNode } from "react";
import { type Equation, type EquationToken, numberParts } from "@/lib/model-asset/equations";
import type { ParameterLaw, StateLaw } from "@/lib/model-asset/laws";
import { humanize } from "@/lib/model-asset/selection";
import { distributionArgumentText, distributionText } from "@/lib/utils/distribution-format";
import { formatModelDate } from "@/lib/utils/format";

const QUIET = "text-muted-foreground";

/** An operand, mechanism or law the model does not assign yet. */
function Unassigned({ title, children }: { readonly title: string; readonly children: ReactNode }) {
  return (
    <span
      title={title}
      className="rounded-[5px] border border-dashed border-muted-foreground/60 px-1 py-px whitespace-nowrap text-muted-foreground"
    >
      {children}
    </span>
  );
}

/** A longer exogenous path is read from its chart; its line gives the extent. */
const PATH_POINTS = 12;
const NBSP = "\u00A0";

export function StateLawText({ law }: { readonly law: StateLaw }) {
  if (law.kind === "law") {
    return (
      <div className="pl-1">
        <span className={QUIET}>~{NBSP}</span>
        <span className="text-foreground/80">{law.law.distribution}</span>
      </div>
    );
  }
  const at = (time: number) =>
    law.timeOrigin === "relative" ? `day ${time}` : formatModelDate(time, law.timeOrigin);
  const first = law.points[0];
  const last = law.points.at(-1);
  return (
    <div className="pl-5 -indent-4">
      <span className={QUIET}>={NBSP}</span>
      {law.points.length > PATH_POINTS && first && last ? (
        <span className="text-foreground/80">
          {law.points.length} values from {at(first.time)} to {at(last.time)}
        </span>
      ) : (
        law.points.map(({ time, value }, index) => (
          <span key={time}>
            {index > 0 && <span className={QUIET}>, </span>}
            <span className="whitespace-nowrap">
              <span className="tabular-nums">{distributionArgumentText(value)}</span>
              <span className={QUIET}> from {at(time)}</span>
            </span>
          </span>
        ))
      )}
    </div>
  );
}

export function ParameterLawText({ law }: { readonly law: ParameterLaw }) {
  switch (law.kind) {
    case "scalar": {
      return <span className="text-foreground/80">{distributionText(law.law)}</span>;
    }
    case "joint": {
      return <span className="text-foreground/80">joint {law.law.distribution}</span>;
    }
    case "unassigned": {
      return <Unassigned title="No law assigned">?</Unassigned>;
    }
  }
}

function Token({ token }: { readonly token: EquationToken }) {
  switch (token.kind) {
    case "symbol": {
      return <span className={QUIET}>{token.text}</span>;
    }
    case "word": {
      return <span className="whitespace-nowrap text-foreground/80">{token.text}</span>;
    }
    case "number": {
      const { mantissa, exponent } = numberParts(token.value);
      return (
        <span
          title={token.role === null ? undefined : humanize(token.role)}
          className="whitespace-nowrap tabular-nums"
        >
          {mantissa}
          {exponent !== null && (
            <>
              {" × 10"}
              <sup>{exponent}</sup>
            </>
          )}
        </span>
      );
    }
    case "state": {
      return <span className="font-medium">{humanize(token.construct.name)}</span>;
    }
    case "parameter": {
      return <span className="font-medium">{humanize(token.parameter.name)}</span>;
    }
    case "unassigned": {
      return <Unassigned title="Unassigned">? {humanize(token.role)}</Unassigned>;
    }
    case "superscript": {
      return (
        <sup>
          <Tokens tokens={token.tokens} />
        </sup>
      );
    }
  }
}

function Tokens({ tokens }: { readonly tokens: readonly EquationToken[] }) {
  return tokens.map((token, index) => (
    // eslint-disable-next-line react/no-array-index-key -- tokens are positional in a fixed equation, and a name or sign can repeat
    <Token key={index} token={token} />
  ));
}

/** Each phrase stays whole while it fits a line, so a long equation breaks between its terms. */
export function Phrases({ equation }: { readonly equation: Equation }) {
  return equation.map((phrase, index) => (
    // eslint-disable-next-line react/no-array-index-key -- phrases are positional in a fixed equation
    <Fragment key={index}>
      {index > 0 && " "}
      <span className="inline-block max-w-full indent-0 align-top">
        <Tokens tokens={phrase} />
      </span>
    </Fragment>
  ));
}
