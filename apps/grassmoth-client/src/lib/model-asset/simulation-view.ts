export type SimulationArmChoice = "both" | "reference" | "intervened";
export type DrawMode = "all" | 24 | 1;

export interface SimulationView {
  readonly mode: DrawMode;
  readonly start: number;
  readonly arms: SimulationArmChoice;
}

export const DEFAULT_SIMULATION_VIEW: SimulationView = {
  mode: "all",
  start: 0,
  arms: "both",
};
