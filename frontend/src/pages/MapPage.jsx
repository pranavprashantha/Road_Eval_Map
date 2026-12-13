import { useEffect, useMemo, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
import MapGL, { Source, Layer, NavigationControl } from "react-map-gl/maplibre";
import { setWorkerUrl } from "maplibre-gl";
import maplibreWorkerUrl from "maplibre-gl/dist/maplibre-gl-worker.mjs?url";
import "maplibre-gl/dist/maplibre-gl.css";
import "./MapPage.css";

// MapLibre looks for its worker file next to its own JS. Vite moves that JS
// (into .vite/deps in dev, into assets/ in a build), so point at the worker directly.
setWorkerUrl(maplibreWorkerUrl);

import useSegments from "../map/useSegments.js";
import { LEGEND_ITEMS, NO_DATA, getCondition } from "../map/conditions.js";
import {
  SOURCE_ID,
  ROADS_LAYER_ID,
  buildFilter,
  casingLayer,
  highlightLayer,
  roadsLayer,
} from "../map/roadLayers.js";
import Legend from "../map/Legend.jsx";
import SegmentPanel from "../map/SegmentPanel.jsx";
import TopBar from "../map/TopBar.jsx";

const MAP_STYLE = "https://tiles.openfreemap.org/styles/positron";
const FALLBACK_VIEW = { longitude: -97.74, latitude: 30.27, zoom: 13 };
const INTERACTIVE_LAYERS = [ROADS_LAYER_ID];

// [[west, south], [east, north]] around a list of features
function boundsOf(features) {
  let west = 180;
  let south = 90;
  let east = -180;
  let north = -90;
  for (const feature of features) {
    for (const [lon, lat] of feature.geometry.coordinates) {
      if (lon < west) west = lon;
      if (lon > east) east = lon;
      if (lat < south) south = lat;
      if (lat > north) north = lat;
    }
  }
  return [[west, south], [east, north]];
}

function panelPadding() {
  // leave room for the side panel (desktop) or bottom sheet (phone)
  if (window.innerWidth < 700) {
    return { top: 120, bottom: Math.round(window.innerHeight * 0.5), left: 30, right: 30 };
  }
  return { top: 100, bottom: 60, left: 60, right: 420 };
}

export default function MapPage() {
  const { status, data, error, retry } = useSegments();
  const [searchParams, setSearchParams] = useSearchParams();
  const mapRef = useRef(null);
  const hoveredIdRef = useRef(null);
  const shownSelectedIdRef = useRef(null);
  const didInitialFitRef = useRef(false);

  const [mapReady, setMapReady] = useState(false);
  const [firstSymbolId, setFirstSymbolId] = useState(undefined);
  const [hoverInfo, setHoverInfo] = useState(null);
  const [hiddenKeys, setHiddenKeys] = useState([]);
  const [mapError, setMapError] = useState(null);
  // changing this key throws away the map and builds a new one (used by "Try again")
  const [mapKey, setMapKey] = useState(0);

  // the selected segment lives in the URL (?segment=...) so links can be shared
  const selectedId = searchParams.get("segment");

  const features = useMemo(() => (data ? data.features : []), [data]);
  const metadata = data ? data.metadata : {};

  // segment_id -> feature
  const featuresById = useMemo(() => {
    const lookup = {};
    for (const feature of features) {
      lookup[feature.properties.segment_id] = feature;
    }
    return lookup;
  }, [features]);

  // how many segments are in each legend class
  const counts = useMemo(() => {
    const result = {};
    for (const feature of features) {
      const key = feature.properties.condition || NO_DATA.key;
      result[key] = (result[key] || 0) + 1;
    }
    return result;
  }, [features]);

  // sorted list of unique street names for the search box
  const roadNames = useMemo(() => {
    const names = new Set();
    for (const feature of features) {
      if (feature.properties.road_name) {
        names.add(feature.properties.road_name);
      }
    }
    return Array.from(names).sort();
  }, [features]);

  const filter = useMemo(() => {
    const visibleKeys = [];
    for (const item of LEGEND_ITEMS) {
      if (!hiddenKeys.includes(item.key)) {
        visibleKeys.push(item.key);
      }
    }
    return buildFilter(visibleKeys);
  }, [hiddenKeys]);

  const selectedFeature = selectedId ? featuresById[selectedId] : undefined;

  function selectSegment(id) {
    const next = new URLSearchParams(searchParams);
    if (id) {
      next.set("segment", id);
    } else {
      next.delete("segment");
    }
    setSearchParams(next, { replace: true });
  }

  // Runs once the base map style is loaded.
  function handleLoad() {
    const map = mapRef.current.getMap();
    // put our roads under the first label layer so street names stay readable
    const layers = map.getStyle().layers || [];
    for (const layer of layers) {
      if (layer.type === "symbol") {
        setFirstSymbolId(layer.id);
        break;
      }
    }
    setMapReady(true);
  }

  // MapLibre reports lots of errors (a missing tile, etc.). We only show the
  // error card when the base style fails, which is before the map has loaded.
  function handleMapError(e) {
    if (!mapReady) {
      const message = e && e.error && e.error.message ? e.error.message : "The base map failed to load";
      setMapError(message);
    }
  }

  function retryMap() {
    hoveredIdRef.current = null;
    shownSelectedIdRef.current = null;
    didInitialFitRef.current = false;
    setHoverInfo(null);
    setMapReady(false);
    setFirstSymbolId(undefined);
    setMapError(null);
    setMapKey(mapKey + 1);
  }

  // First time both the map and the data are ready: zoom to the shared
  // segment if the URL has one, otherwise to the data's bbox.
  useEffect(() => {
    if (!mapReady || !data || didInitialFitRef.current) {
      return;
    }
    const map = mapRef.current;
    if (!map) {
      return;
    }
    didInitialFitRef.current = true;
    if (selectedFeature) {
      map.fitBounds(boundsOf([selectedFeature]), { padding: panelPadding(), maxZoom: 17, duration: 0 });
      return;
    }
    const bbox = data.metadata.bbox;
    if (Array.isArray(bbox) && bbox.length === 4) {
      map.fitBounds([[bbox[0], bbox[1]], [bbox[2], bbox[3]]], { padding: 20, duration: 0 });
    }
  }, [mapReady, data, selectedFeature]);

  // Keep the "selected" feature-state in sync with the selected segment.
  useEffect(() => {
    if (!mapReady || !data) {
      return;
    }
    const map = mapRef.current?.getMap();
    if (!map || !map.getSource(SOURCE_ID)) {
      return;
    }
    const oldId = shownSelectedIdRef.current;
    if (oldId && oldId !== selectedId) {
      map.setFeatureState({ source: SOURCE_ID, id: oldId }, { selected: false });
    }
    if (selectedFeature) {
      map.setFeatureState({ source: SOURCE_ID, id: selectedId }, { selected: true });
      shownSelectedIdRef.current = selectedId;
    } else {
      shownSelectedIdRef.current = null;
    }
  }, [mapReady, data, selectedId, selectedFeature]);

  // A shared link with an id that isn't in the data: drop it from the URL.
  useEffect(() => {
    if (status === "ready" && selectedId && !featuresById[selectedId]) {
      const next = new URLSearchParams(searchParams);
      next.delete("segment");
      setSearchParams(next, { replace: true });
    }
  }, [status, selectedId, featuresById, searchParams, setSearchParams]);

  // Escape closes the side panel (but not while typing in the search box,
  // where Escape just clears the text).
  useEffect(() => {
    function handleKey(e) {
      const typing = e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA";
      if (e.key === "Escape" && !typing && searchParams.has("segment")) {
        const next = new URLSearchParams(searchParams);
        next.delete("segment");
        setSearchParams(next, { replace: true });
      }
    }
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [searchParams, setSearchParams]);

  function setHovered(id) {
    const map = mapRef.current?.getMap();
    if (!map || !map.getSource(SOURCE_ID)) {
      hoveredIdRef.current = null;
      return;
    }
    if (hoveredIdRef.current !== null && hoveredIdRef.current !== id) {
      map.setFeatureState({ source: SOURCE_ID, id: hoveredIdRef.current }, { hover: false });
    }
    if (id !== null) {
      map.setFeatureState({ source: SOURCE_ID, id: id }, { hover: true });
    }
    hoveredIdRef.current = id;
  }

  function handleMouseMove(e) {
    const feature = e.features && e.features[0];
    if (!feature) {
      setHovered(null);
      setHoverInfo(null);
      return;
    }
    setHovered(feature.id);
    setHoverInfo({
      x: e.point.x,
      y: e.point.y,
      name: feature.properties.road_name || "Unnamed road",
      condition: feature.properties.condition || null,
    });
  }

  function handleMouseLeave() {
    setHovered(null);
    setHoverInfo(null);
  }

  function handleClick(e) {
    const feature = e.features && e.features[0];
    if (feature) {
      selectSegment(feature.properties.segment_id);
    } else {
      selectSegment(null);
    }
  }

  function toggleClass(key) {
    if (hiddenKeys.includes(key)) {
      setHiddenKeys(hiddenKeys.filter((k) => k !== key));
    } else {
      setHiddenKeys([...hiddenKeys, key]);
    }
  }

  function zoomToRoad(name) {
    const matches = [];
    for (const feature of features) {
      if (feature.properties.road_name === name) {
        matches.push(feature);
      }
    }
    if (matches.length > 0 && mapRef.current) {
      mapRef.current.fitBounds(boundsOf(matches), { padding: 80, maxZoom: 17 });
    }
  }

  const hoverCondition = hoverInfo ? getCondition(hoverInfo.condition) : null;

  return (
    // "has-selection" lets the CSS hide the legend on phones while the sheet is open
    <div className={"map-page" + (selectedFeature ? " has-selection" : "")}>
      <MapGL
        key={mapKey}
        ref={mapRef}
        initialViewState={FALLBACK_VIEW}
        mapStyle={MAP_STYLE}
        style={{ width: "100%", height: "100%" }}
        interactiveLayerIds={INTERACTIVE_LAYERS}
        cursor={hoverInfo ? "pointer" : "grab"}
        onLoad={handleLoad}
        onError={handleMapError}
        onMouseMove={handleMouseMove}
        onMouseLeave={handleMouseLeave}
        onClick={handleClick}
      >
        <NavigationControl position="top-right" showCompass={false} />

        {mapReady && data && (
          <Source id={SOURCE_ID} type="geojson" data={data} promoteId="segment_id">
            <Layer {...casingLayer} filter={filter} beforeId={firstSymbolId} />
            <Layer {...highlightLayer} filter={filter} beforeId={firstSymbolId} />
            <Layer {...roadsLayer} filter={filter} beforeId={firstSymbolId} />
          </Source>
        )}
      </MapGL>

      {hoverInfo && (
        <div className="map-tooltip" style={{ left: hoverInfo.x, top: hoverInfo.y }}>
          <strong>{hoverInfo.name}</strong>
          <span>
            <span className="photo-dot" style={{ backgroundColor: hoverCondition.color }}></span>
            {hoverInfo.condition ? hoverCondition.label : "Not rated yet"}
          </span>
        </div>
      )}

      <TopBar roadNames={roadNames} isSample={metadata.sample === true} onPickRoad={zoomToRoad} />

      {status === "ready" && (
        <Legend
          counts={counts}
          hiddenKeys={hiddenKeys}
          onToggle={toggleClass}
        />
      )}

      {selectedFeature && (
        // keyed on the id so the panel starts fresh for each road
        <SegmentPanel key={selectedId} feature={selectedFeature} onClose={() => selectSegment(null)} />
      )}

      {status === "loading" && (
        <div className="map-card map-status">Loading road data…</div>
      )}

      {mapError && (
        <div className="map-card map-status map-error" role="alert">
          <p><strong>We couldn't load the base map.</strong></p>
          <p className="map-error-detail">{mapError}</p>
          <button type="button" className="primary-button" onClick={retryMap}>Try again</button>
        </div>
      )}

      {!mapError && status === "error" && (
        <div className="map-card map-status map-error" role="alert">
          <p><strong>We couldn't load the road data.</strong></p>
          <p className="map-error-detail">{error}</p>
          <button type="button" className="primary-button" onClick={retry}>Try again</button>
        </div>
      )}
    </div>
  );
}
