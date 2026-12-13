import { useState } from "react";
import { X } from "lucide-react";
import { getCondition } from "./conditions.js";

const PLACEHOLDER = "/images/placeholder.svg";

// Some class colours are too light to read as text on white, so the
// condition word uses a darker shade. The dot next to it keeps the map colour.
const TEXT_COLORS = { good: "#4D7C0F", fair: "#A16207", poor: "#C2410C" };

function formatLength(meters) {
  if (meters === null || meters === undefined) {
    return "—";
  }
  if (meters < 1000) {
    return `${Math.round(meters)} m`;
  }
  return `${(meters / 1000).toFixed(2)} km`;
}

function formatWords(text) {
  if (!text) {
    return "—";
  }
  const words = text.replaceAll("_", " ");
  return words.charAt(0).toUpperCase() + words.slice(1);
}

// If a photo fails to load, show the placeholder instead (only once).
function showPlaceholder(e) {
  if (!e.currentTarget.src.endsWith(PLACEHOLDER)) {
    e.currentTarget.src = PLACEHOLDER;
  }
}

// MapPage gives this component key={segment_id}, so the phone sheet
// goes back to its small size whenever a different road is picked.
export default function SegmentPanel({ feature, onClose }) {
  const props = feature.properties;
  const condition = getCondition(props.condition);
  // "== null" catches both null and a missing field
  const rated = props.condition != null;
  const images = Array.isArray(props.images) ? props.images : [];

  // phones only: is the bottom sheet pulled up to full size?
  const [expanded, setExpanded] = useState(false);

  // Title: the street name, else the road type, else "Unnamed road".
  const roadType = props.highway ? formatWords(props.highway) : null;
  let title = "Unnamed road";
  let titleIsRoadType = false;
  if (props.road_name) {
    title = props.road_name;
  } else if (roadType) {
    title = roadType;
    titleIsRoadType = true;
  }

  // Subtitle: road type and length, without repeating the title.
  const subtitleParts = [];
  if (roadType && !titleIsRoadType) {
    subtitleParts.push(roadType);
  }
  if (props.length_m !== null && props.length_m !== undefined) {
    subtitleParts.push(formatLength(props.length_m));
  }
  // be honest that the title is only the road type
  if (titleIsRoadType) {
    subtitleParts.push("No street name");
  }

  const conditionTextColor = TEXT_COLORS[condition.key] || condition.color;

  return (
    <aside
      className={"map-card segment-panel" + (expanded ? " is-expanded" : "")}
      aria-label="Road segment details"
    >
      {/* grab handle, only shown on phones (see MapPage.css) */}
      <button
        type="button"
        className="sheet-handle"
        onClick={() => setExpanded(!expanded)}
        aria-label={expanded ? "Collapse details" : "Expand details"}
        aria-expanded={expanded}
      >
        <span className="sheet-handle-bar"></span>
      </button>

      <div className="panel-header">
        <h2 className="panel-title">{title}</h2>
        <button type="button" className="icon-button" onClick={onClose} aria-label="Close details">
          <X size={18} />
        </button>
      </div>

      {subtitleParts.length > 0 && (
        <p className="panel-subtitle">{subtitleParts.join(" · ")}</p>
      )}

      {rated ? (
        <div className="panel-score">
          <p className="score-line">
            <span className="score-number">{props.score == null ? "—" : props.score}</span>
            <span className="score-out-of">/100</span>
          </p>
          <p className="score-condition" style={{ color: conditionTextColor }}>
            <span className="photo-dot" style={{ backgroundColor: condition.color }}></span>
            {condition.label}
          </p>
        </div>
      ) : (
        <div className="panel-score">
          <p className="panel-unrated">Not rated yet</p>
          <p className="panel-note">No street photos have been matched to this segment yet.</p>
        </div>
      )}

      <dl className="panel-facts">
        {rated && (
          <div>
            <dt>Confidence</dt>
            <dd>{props.confidence == null ? "—" : `${Math.round(props.confidence * 100)}%`}</dd>
          </div>
        )}
        <div>
          <dt>Photos</dt>
          <dd>{props.image_count != null ? props.image_count : images.length}</dd>
        </div>
        {props.osm_smoothness && (
          <div>
            <dt>OSM smoothness</dt>
            <dd>{formatWords(props.osm_smoothness)}</dd>
          </div>
        )}
      </dl>

      {images.length > 0 && (
        <section className="panel-photos">
          <h3 className="panel-section-label">
            Street photos <span className="panel-section-count">{images.length}</span>
          </h3>
          <div className="photo-strip">
            {images.map((image, index) => {
              const photoCondition = getCondition(image.condition);
              return (
                <figure key={index} className="photo">
                  <img src={image.url || PLACEHOLDER} alt={`Street photo ${index + 1}`} loading="lazy" onError={showPlaceholder} />
                  <figcaption>
                    <span className="photo-dot" style={{ backgroundColor: photoCondition.color }}></span>
                    {photoCondition.label}
                    {image.captured_at && <span className="photo-date">{image.captured_at}</span>}
                  </figcaption>
                </figure>
              );
            })}
          </div>
        </section>
      )}

      <p className="panel-id">{props.segment_id}</p>
    </aside>
  );
}
