// Map layer settings for the road segments.
import { CONDITIONS, NO_DATA } from "./conditions.js";

export const SOURCE_ID = "segments";
export const ROADS_LAYER_ID = "roads";

// condition, with null turned into "none" so expressions can compare it
const CONDITION_OR_NONE = ["coalesce", ["get", "condition"], NO_DATA.key];
const IS_RATED = ["!=", CONDITION_OR_NONE, NO_DATA.key];

function buildColorMatch() {
  const expression = ["match", CONDITION_OR_NONE];
  for (const c of CONDITIONS) {
    expression.push(c.key, c.color);
  }
  expression.push(NO_DATA.color);
  return expression;
}

// Width grows with zoom. Unrated roads are a bit thinner.
function widthByZoom(ratedAt11, ratedAt16, unratedAt11, unratedAt16) {
  return [
    "interpolate", ["linear"], ["zoom"],
    11, ["case", IS_RATED, ratedAt11, unratedAt11],
    16, ["case", IS_RATED, ratedAt16, unratedAt16],
  ];
}

// Which roads to show: only the classes that are switched on in the legend.
// (Confidence is shown in the details panel, not used to filter or fade roads.)
export function buildFilter(visibleKeys) {
  return ["in", CONDITION_OR_NONE, ["literal", visibleKeys]];
}

export const casingLayer = {
  id: "roads-casing",
  type: "line",
  layout: { "line-cap": "round", "line-join": "round" },
  paint: {
    "line-color": "#FFFFFF",
    "line-width": widthByZoom(2.5, 9, 1.8, 5.5),
  },
};

export const highlightLayer = {
  id: "roads-highlight",
  type: "line",
  layout: { "line-cap": "round", "line-join": "round" },
  paint: {
    "line-color": "#1E3A24",
    "line-width": widthByZoom(5, 12, 4, 9),
    "line-opacity": [
      "case",
      ["boolean", ["feature-state", "selected"], false], 1,
      ["boolean", ["feature-state", "hover"], false], 0.6,
      0,
    ],
  },
};

export const roadsLayer = {
  id: ROADS_LAYER_ID,
  type: "line",
  layout: { "line-cap": "round", "line-join": "round" },
  paint: {
    "line-color": buildColorMatch(),
    "line-width": widthByZoom(1, 6, 0.6, 3.5),
  },
};
