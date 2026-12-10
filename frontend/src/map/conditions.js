// One place for the condition classes and their colours.
// Landing.css uses the same colours in its --class-* variables.

export const CONDITIONS = [
  { key: "excellent", label: "Excellent", color: "#2E7D32" },
  { key: "good", label: "Good", color: "#7CB342" },
  { key: "fair", label: "Fair", color: "#EAB308" },
  { key: "poor", label: "Poor", color: "#E0785A" },
  { key: "critical", label: "Critical", color: "#DC2626" },
];

export const NO_DATA = { key: "none", label: "No data", color: "#B0B0B0" };

// Every legend row, in order: the 5 classes, then "No data".
export const LEGEND_ITEMS = [...CONDITIONS, NO_DATA];

export const CONDITION_KEYS = CONDITIONS.map((c) => c.key);

// Find the class info for a condition value (null means "No data").
export function getCondition(condition) {
  for (const c of CONDITIONS) {
    if (c.key === condition) {
      return c;
    }
  }
  return NO_DATA;
}
