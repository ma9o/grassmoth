import { Fragment } from "react";
import type { EntityLink, EntityPresentation } from "@/lib/model-asset/entities";
import type { EntitySelection } from "@/lib/model-asset/selection";
import { OwnerLink } from "./scope-primitives";

/** Render an inline owner or relationship breadcrumb beside the details title. */
export function DefinitionContext({
  entity,
  ownerLink,
  onSelect,
}: {
  readonly entity: EntityPresentation;
  readonly ownerLink?: EntityLink;
  readonly onSelect: (selection: EntitySelection) => void;
}) {
  const { selection, relationships } = entity;
  const relationship = (link: EntityLink) => (
    <OwnerLink onClick={() => onSelect(link.selection)}>{link.label}</OwnerLink>
  );
  if (selection.kind === "edge" && relationships.length > 0) {
    return (
      <span
        aria-label="Edge connection"
        className="inline-flex min-w-0 flex-wrap items-center gap-1 text-[11px] text-muted-foreground"
      >
        {relationships.map((link, index) => (
          <Fragment key={link.selection.id}>
            {index > 0 && <span aria-label="causes">→</span>}
            {relationship(link)}
          </Fragment>
        ))}
      </span>
    );
  }
  if (selection.kind === "indicator" && relationships.length > 0) {
    return (
      <span className="inline-flex min-w-0 flex-wrap items-center gap-1 text-[11px] text-muted-foreground">
        <span>of</span>
        {relationships.map((link) => (
          <Fragment key={link.selection.id}>{relationship(link)}</Fragment>
        ))}
      </span>
    );
  }
  if (selection.kind === "construct" && ownerLink) {
    return (
      <span className="inline-flex min-w-0 flex-wrap items-center gap-1 text-[11px] text-muted-foreground">
        <span>on</span>
        {relationship(ownerLink)}
      </span>
    );
  }
  return null;
}
