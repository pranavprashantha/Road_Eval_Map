import { useState } from "react";
import { LEGEND_ITEMS } from "./conditions.js";

export default function Legend({ counts, hiddenKeys, onToggle }) {
  // start closed on phones so the map isn't covered
  const [open, setOpen] = useState(() => window.innerWidth >= 700);

  // total number of segments, used for the bar and the percentages
  let total = 0;
  for (const item of LEGEND_ITEMS) {
    total += counts[item.key] || 0;
  }

  function percentOf(count) {
    if (total === 0) {
      return 0;
    }
    return Math.round((count / total) * 100);
  }

  return (
    <div className="map-card legend">
      <button
        type="button"
        className="legend-header"
        onClick={() => setOpen(!open)}
        aria-expanded={open}
      >
        <span>Road condition</span>
        <span className="legend-chevron" aria-hidden="true">{open ? "−" : "+"}</span>
      </button>

      {/* One stacked bar showing the share of each class.
          It stays visible when the legend is collapsed. */}
      <div className="legend-bar" aria-hidden="true">
        {LEGEND_ITEMS.map((item) => {
          const count = counts[item.key] || 0;
          const share = total === 0 ? 0 : (count / total) * 100;
          const hidden = hiddenKeys.includes(item.key);
          return (
            <span
              key={item.key}
              className="legend-bar-part"
              style={{ width: share + "%", backgroundColor: item.color, opacity: hidden ? 0.25 : 1 }}
            ></span>
          );
        })}
      </div>

      {open && (
        <div className="legend-body">
          <ul className="legend-list">
            {LEGEND_ITEMS.map((item) => {
              const hidden = hiddenKeys.includes(item.key);
              const count = counts[item.key] || 0;
              return (
                <li key={item.key}>
                  <button
                    type="button"
                    className={"legend-row" + (hidden ? " is-hidden" : "")}
                    onClick={() => onToggle(item.key)}
                    aria-pressed={!hidden}
                    title={hidden ? "Show these roads" : "Hide these roads"}
                  >
                    {/* hidden classes get a hollow swatch */}
                    <span
                      className="legend-swatch"
                      style={{ borderColor: item.color, backgroundColor: hidden ? "transparent" : item.color }}
                    ></span>
                    <span className="legend-label">{item.label}</span>
                    <span className="legend-count">
                      {count.toLocaleString()}
                      <span className="legend-percent"> · {percentOf(count)}%</span>
                    </span>
                  </button>
                </li>
              );
            })}
          </ul>

          <p className="legend-hint">Tap a class to hide it. Tap a road for details.</p>
        </div>
      )}
    </div>
  );
}
