import { useEffect, useState } from "react";
import { CONDITION_KEYS } from "./conditions.js";

const DATA_URL = "/data/road_segments.geojson";

// Check one feature against BACKEND_CONTRACT.md. Returns true if we can draw it.
function isValidFeature(feature) {
  if (!feature || !feature.geometry || !feature.properties) {
    return false;
  }
  if (feature.geometry.type !== "LineString") {
    return false;
  }
  const coords = feature.geometry.coordinates;
  if (!Array.isArray(coords) || coords.length < 2) {
    return false;
  }
  const props = feature.properties;
  if (typeof props.segment_id !== "string") {
    return false;
  }
  if (props.condition !== null && !CONDITION_KEYS.includes(props.condition)) {
    return false;
  }
  return true;
}

// Loads the road segments file.
// Returns { status: "loading" | "error" | "ready", data, error, retry }
export default function useSegments() {
  const [status, setStatus] = useState("loading");
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let cancelled = false;

    fetch(DATA_URL)
      .then((response) => {
        if (!response.ok) {
          throw new Error(`Server said ${response.status}`);
        }
        return response.json();
      })
      .then((json) => {
        if (cancelled) {
          return;
        }
        if (!json || !Array.isArray(json.features)) {
          throw new Error("The road data file is not a FeatureCollection");
        }

        const good = [];
        let skipped = 0;
        for (const feature of json.features) {
          if (isValidFeature(feature)) {
            good.push(feature);
          } else {
            skipped++;
          }
        }
        if (skipped > 0) {
          console.warn(`StreetGrade: skipped ${skipped} invalid road segment(s)`);
        }

        setData({
          type: "FeatureCollection",
          metadata: json.metadata || {},
          features: good,
        });
        setStatus("ready");
      })
      .catch((err) => {
        if (cancelled) {
          return;
        }
        setError(err.message || "Unknown error");
        setStatus("error");
      });

    return () => {
      cancelled = true;
    };
  }, [attempt]);

  function retry() {
    setStatus("loading");
    setError(null);
    setAttempt(attempt + 1);
  }

  return { status, data, error, retry };
}
