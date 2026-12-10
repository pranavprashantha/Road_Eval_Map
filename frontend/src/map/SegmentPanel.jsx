import { X } from "lucide-react";
import { getCondition } from "./conditions.js";

const PLACEHOLDER = "/images/placeholder.svg";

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

export default function SegmentPanel({ feature, onClose }) {
  const props = feature.properties;
  const condition = getCondition(props.condition);
  const rated = props.condition !== null;
  const images = Array.isArray(props.images) ? props.images : [];

  return (
    <aside className="map-card segment-panel" aria-label="Road segment details">
      <div className="panel-header">
        <h2 className="panel-title">{props.road_name || "Unnamed road"}</h2>
        <button type="button" className="icon-button" onClick={onClose} aria-label="Close details">
          <X size={20} />
        </button>
      </div>

      {rated ? (
        <span className="condition-badge" style={{ backgroundColor: condition.color }}>
          {condition.label}
        </span>
      ) : (
        <span className="condition-badge no-data">Not rated yet</span>
      )}

      <dl className="panel-stats">
        {rated && (
          <>
            <div>
              <dt>Score</dt>
              <dd>{props.score === null ? "—" : `${props.score} / 100`}</dd>
            </div>
            <div>
              <dt>Confidence</dt>
              <dd>{props.confidence === null ? "—" : `${Math.round(props.confidence * 100)}%`}</dd>
            </div>
          </>
        )}
        <div>
          <dt>Photos</dt>
          <dd>{props.image_count}</dd>
        </div>
        <div>
          <dt>Length</dt>
          <dd>{formatLength(props.length_m)}</dd>
        </div>
        <div>
          <dt>Road type</dt>
          <dd>{formatWords(props.highway)}</dd>
        </div>
        {props.osm_smoothness && (
          <div>
            <dt>OSM smoothness</dt>
            <dd>{formatWords(props.osm_smoothness)}</dd>
          </div>
        )}
      </dl>

      {!rated && (
        <p className="panel-note">No street photos have been matched to this segment yet.</p>
      )}

      {images.length > 0 && (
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
      )}

      <p className="panel-id">{props.segment_id}</p>
    </aside>
  );
}
