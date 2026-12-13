import { useState } from "react";
import { Link } from "react-router-dom";
import { Search } from "lucide-react";

export default function TopBar({ roadNames, isSample, onPickRoad }) {
  const [query, setQuery] = useState("");
  const [notFound, setNotFound] = useState(false);

  // find a name that matches what was typed (ignoring upper/lower case)
  function findName(text) {
    const wanted = text.trim().toLowerCase();
    for (const name of roadNames) {
      if (name.toLowerCase() === wanted) {
        return name;
      }
    }
    return null;
  }

  function handleChange(e) {
    const text = e.target.value;
    setQuery(text);
    setNotFound(false);
    // Only jump when an option was picked from the list, not while typing.
    // Chrome marks a pick as "insertReplacementText"; Firefox sends no inputType.
    const inputType = e.nativeEvent.inputType;
    if (inputType === undefined || inputType === "insertReplacementText") {
      const name = findName(text);
      if (name) {
        onPickRoad(name);
      }
    }
  }

  function handleSubmit(e) {
    e.preventDefault();
    const name = findName(query);
    if (name) {
      onPickRoad(name);
    } else if (query.trim() !== "") {
      setNotFound(true);
    }
  }

  return (
    <header className="map-card map-topbar">
      <div className="topbar-brand">
        <Link to="/" className="brand-link">StreetGrade</Link>
        {isSample && (
          <span className="sample-note" title="Ratings in this file are randomly generated placeholders">
            <span className="sample-dot" aria-hidden="true"></span>
            Sample data
          </span>
        )}
      </div>

      <form className="topbar-search" onSubmit={handleSubmit} role="search">
        <Search size={16} className="search-icon" aria-hidden="true" />
        <input
          type="search"
          list="road-names"
          placeholder="Search a street…"
          value={query}
          onChange={handleChange}
          aria-label="Search for a street by name"
          aria-invalid={notFound}
        />
        <datalist id="road-names">
          {roadNames.map((name) => (
            <option key={name} value={name} />
          ))}
        </datalist>
        {notFound && <span className="search-error">No street with that name</span>}
      </form>
    </header>
  );
}
