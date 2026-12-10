import { useState } from "react";
import { LEGEND_ITEMS } from "./conditions.js";

export default function Legend({ counts, hiddenKeys, onToggle, minConfidence, onMinConfidenceChange }) {
  // start closed on phones so the map isn't covered
  const [open, setOpen] = useState(() => window.innerWidth >= 700);

  return (
    <div className="map-card legend">
      <button
        type="button"
        className="legend-header"
        onClick={() => setOpen(!open)}
        aria-expanded={open}
      >
        <span>Road condition</span>
        <span className="legend-chevron">{open ? "−" : "+"}</span>
      </button>

      {open && (
        <div className="legend-body">
          <ul className="legend-list">
            {LEGEND_ITEMS.map((item) => {
              const hidden = hiddenKeys.includes(item.key);
              return (
                <li key={item.key}>
                  <button
                    type="button"
                    className={"legend-row" + (hidden ? " is-hidden" : "")}
                    onClick={() => onToggle(item.key)}
                    aria-pressed={!hidden}
                    title={hidden ? "Show these roads" : "Hide these roads"}
                  >
                    <span className="legend-swatch" style={{ backgroundColor: item.color }}></span>
                    <span className="legend-label">{item.label}</span>
                    <span className="legend-count">{(counts[item.key] || 0).toLocaleString()}</span>
                  </button>
                </li>
              );
            })}
          </ul>

          <label className="legend-slider">
            <span>
              Min. confidence: <strong>{Math.round(minConfidence * 100)}%</strong>
            </span>
            <input
              type="range"
              min="0"
              max="1"
              step="0.05"
              value={minConfidence}
              onChange={(e) => onMinConfidenceChange(Number(e.target.value))}
            />
          </label>
          <p className="legend-hint">Click a class to show or hide it. Faded lines are less certain.</p>
        </div>
      )}
    </div>
  );
}
