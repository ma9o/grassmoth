import { Fragment } from "react";
import type { EntityLink, EntityPresentation } from "@/lib/model-asset/entities";
import type { EntitySelection } from "@/lib/model-asset/selection";
import { OwnerLink } from "./scope-primitives";

/** Render the selected entity and links to its related model entities. */
export function DefinitionContext({
  entity,
  onSelect,
}: {
  readonly entity: EntityPresentation;
  readonly onSelect: (selection: EntitySelection) => void;
}) {
  const { selection, relationships } = entity;
  const relationship = (link: EntityLink) => (
    <OwnerLink onClick={() => onSelect(link.selection)}>{link.label}</OwnerLink>
  );
  if (selection.kind === "edge") {
    return (
      <div
        aria-label="Edge connection"
        className="flex flex-none flex-wrap items-center gap-1.5 rounded-md border border-border/70 bg-card/85 px-2.5 py-1 text-[11px]"
      >
        {relationships.map((link, index) => (
          <Fragment key={link.selection.id}>
            {index > 0 && (
              <span aria-label="causes" className="text-muted-foreground">
                →
              </span>
            )}
            {relationship(link)}
          </Fragment>
        ))}
      </div>
    );
  }
  if (selection.kind === "indicator") {
    return (
      <div className="flex-none rounded-md border border-border/70 bg-card/85 px-2.5 py-1 text-[11px]">
        <p className="m-0 text-muted-foreground">
          Indicator of{" "}
          {relationships.map((link) => (
            <Fragment key={link.selection.id}>{relationship(link)}</Fragment>
          ))}
        </p>
      </div>
    );
  }
  return null;
}
