# StreetGrade (frontend)

A map of road conditions in Austin, TX. Every road segment is coloured by its rating
(excellent, good, fair, poor, critical, or grey for "no data").

Built with React 19, Vite, React Router, MapLibre GL and react-map-gl.
The base map comes from [OpenFreeMap](https://openfreemap.org) (no API key needed).

## Run it

```bash
cd frontend
npm install
npm run dev      # http://localhost:5173  (map is at /map)
npm run lint
npm run build    # output goes to dist/
```

## Sample data

Until the model is ready, the map uses **fake ratings on real OpenStreetMap roads**.
The map shows a "Sample data" badge when the file says `"sample": true`.

To make a fresh sample file (needs internet, Python 3, no extra packages):

```bash
python3 scripts/make_sample_segments.py   # run from the project root
```

This writes `frontend/public/data/road_segments.geojson`. Ratings are seeded, so the
same OSM data gives the same output.

## Real data

Put the real files here, following `BACKEND_CONTRACT.md` in the project root:

- `frontend/public/data/road_segments.geojson` (all segments, rated or not)
- `frontend/public/images/` (street photos, referenced by each segment's `images[].url`)

Leave out `"sample": true` in the metadata and the badge goes away.

## Where things are

- `src/pages/Landing.jsx` the landing page
- `src/pages/MapPage.jsx` the map page
- `src/map/` map pieces: data loading, layer styles, legend, side panel, top bar
- `src/map/conditions.js` the condition classes and colours (used everywhere)

Note: the app uses `BrowserRouter`, so when you deploy, the host must send unknown
paths (like `/map`) to `index.html`.
