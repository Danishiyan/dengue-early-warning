"use strict";

// district (as in the data) -> [column, row] on the 5x9 tile grid, north to south.
const AREA_POSITIONS = {
  Jaffna: [2, 1],
  Kilinochchi: [2, 2],
  Mullaitivu: [3, 2],
  Mannar: [1, 3],
  Vavuniya: [2, 3],
  Trincomalee: [4, 3],
  Puttalam: [1, 4],
  Anuradhapura: [2, 4],
  Polonnaruwa: [3, 4],
  Batticaloa: [5, 4],
  Kurunegala: [2, 5],
  Matale: [3, 5],
  Kalmune: [5, 5],
  Gampaha: [1, 6],
  Kegalle: [2, 6],
  Kandy: [3, 6],
  Badulla: [4, 6],
  Ampara: [5, 6],
  Colombo: [1, 7],
  Ratnapura: [2, 7],
  NuwaraEliya: [3, 7],
  Monaragala: [4, 7],
  Kalutara: [1, 8],
  Hambanthota: [4, 8],
  Galle: [2, 9],
  Matara: [3, 9],
};

// Districts whose data name differs from the name shown on a tile.
const DISPLAY_NAMES = {
  Kalmune: "Kalmunai",
  NuwaraEliya: "Nuwara Eliya",
  Hambanthota: "Hambantota",
};

// +1 week is left out: its week is already over when the data arrives. The API still has it.
const HORIZONS = [2, 4];
const START_HORIZON = 4;
const CI_BADGE_URL = "https://github.com/Danishiyan/dengue-early-warning/actions/workflows/ci.yml/badge.svg";
const CI_WORKFLOW_URL = "https://github.com/Danishiyan/dengue-early-warning/actions/workflows/ci.yml";
const MODEL_CARD_URL = "https://github.com/Danishiyan/dengue-early-warning/blob/main/docs/MODEL_CARD.md";
const RESULTS_URL = "https://github.com/Danishiyan/dengue-early-warning#results";

const statusStrip = document.getElementById("status-strip");
const warningBanner = document.getElementById("warning-banner");
const errorState = document.getElementById("error-state");
const errorMessages = document.getElementById("error-messages");
const dashboard = document.getElementById("dashboard");
const horizonToggle = document.getElementById("horizon-toggle");
const tileMap = document.getElementById("tile-map");
const sidePanel = document.getElementById("side-panel");

const state = {
  readyData: null,
  readyError: null,
  readyPending: true,
  forecastsByHorizon: {},
  horizonErrors: {},
  horizonPending: allPending(),
  selectedHorizon: START_HORIZON,
  selectedDistrict: "Colombo",
};

function allPending() {
  return Object.fromEntries(HORIZONS.map((horizon) => [horizon, true]));
}

function resetState() {
  state.readyData = null;
  state.readyError = null;
  state.readyPending = true;
  state.forecastsByHorizon = {};
  state.horizonErrors = {};
  state.horizonPending = allPending();
  state.selectedHorizon = START_HORIZON;

  for (const button of horizonToggle.querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(Number(button.dataset.weeksAhead) === START_HORIZON));
  }
}

function clearChildren(element) {
  while (element.firstChild) {
    element.removeChild(element.firstChild);
  }
}

function el(tag, options = {}, children = []) {
  const node = document.createElement(tag);
  if (options.className) node.className = options.className;
  if (options.text !== undefined) node.textContent = options.text;
  if (options.attrs) {
    for (const [name, value] of Object.entries(options.attrs)) {
      node.setAttribute(name, value);
    }
  }
  for (const child of children) {
    node.appendChild(child);
  }
  return node;
}

function levelFor(cases) {
  if (cases < 20) return 0;
  if (cases < 100) return 1;
  if (cases < 300) return 2;
  return 3;
}

async function fetchJson(url) {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`${url} returned ${response.status}`);
  }
  return response.json();
}

async function loadReady() {
  try {
    state.readyData = await fetchJson("/ready");
  } catch (err) {
    state.readyError = err;
  } finally {
    state.readyPending = false;
    updateUI();
  }
}

async function loadHorizon(horizon) {
  try {
    state.forecastsByHorizon[horizon] = await fetchJson(`/forecasts?weeks_ahead=${horizon}`);
  } catch (err) {
    state.horizonErrors[horizon] = err;
  } finally {
    state.horizonPending[horizon] = false;
    updateUI();
  }
}

async function loadData() {
  resetState();
  updateUI();
  loadReady();
  await loadHorizon(START_HORIZON);
  for (const horizon of HORIZONS) {
    if (horizon !== START_HORIZON) loadHorizon(horizon);
  }
}

function updateUI() {
  renderStatusStrip();
  renderErrorBox();

  const hasStart = !!state.forecastsByHorizon[START_HORIZON];
  dashboard.hidden = !hasStart;
  if (hasStart) {
    renderWarningBanner();
    renderTileMap();
    renderSidePanel();
    updateHorizonButtonsAvailability();
  }
}

function renderStatusStrip() {
  clearChildren(statusStrip);

  const readyKnown = !state.readyPending;
  const isReady = readyKnown && !!state.readyData && state.readyData.status === "ready";
  let pillClass = "status-pill";
  let pillText = "Checking API status…";
  if (readyKnown) {
    pillClass += isReady ? " ready" : " not-ready";
    pillText = isReady ? "API ready" : "API not ready";
  }
  statusStrip.appendChild(el("span", { className: pillClass, text: pillText }));

  const current = state.forecastsByHorizon[state.selectedHorizon] || state.forecastsByHorizon[START_HORIZON];
  if (current) {
    statusStrip.appendChild(
      el("span", { text: `Data last week: ${current.data_last_week} · ${current.data_age_weeks} weeks old` })
    );
    if (current.stale) {
      statusStrip.appendChild(el("span", { className: "stale-chip", text: "STALE" }));
    }
    statusStrip.appendChild(el("span", { text: `Model: ${current.model_version}` }));
  } else if (state.horizonPending[START_HORIZON]) {
    statusStrip.appendChild(
      el("span", {
        className: "loading-message",
        text: "Waking up the free server, this can take up to a minute…",
      })
    );
  }

  const badgeLink = el("a", {
    className: "ci-badge",
    attrs: { href: CI_WORKFLOW_URL, target: "_blank", rel: "noopener" },
  });
  badgeLink.appendChild(el("img", { attrs: { src: CI_BADGE_URL, alt: "GitHub Actions CI status" } }));
  statusStrip.appendChild(badgeLink);
}

function renderErrorBox() {
  clearChildren(errorMessages);
  const messages = [];

  if (!state.readyPending && !state.readyData) {
    const detail = state.readyError && state.readyError.message ? `: ${state.readyError.message}` : ".";
    messages.push(`API not ready${detail}`);
  }
  if (!state.horizonPending[START_HORIZON] && !state.forecastsByHorizon[START_HORIZON]) {
    const error = state.horizonErrors[START_HORIZON];
    const detail = error && error.message ? ` ${error.message}` : "";
    messages.push(`Could not load the forecast data.${detail}`);
  }

  errorState.hidden = messages.length === 0;
  for (const message of messages) {
    errorMessages.appendChild(el("p", { className: "error-message", text: message }));
  }
}

function renderWarningBanner() {
  const current = state.forecastsByHorizon[state.selectedHorizon];
  clearChildren(warningBanner);
  if (!current || !current.stale) {
    warningBanner.hidden = true;
    return;
  }
  warningBanner.hidden = false;
  if (current.warning) {
    warningBanner.appendChild(el("p", { text: current.warning }));
  }
  warningBanner.appendChild(el("p", { text: "Not an official Ministry of Health tool." }));
}

function renderTileMap() {
  clearChildren(tileMap);
  const current = state.forecastsByHorizon[state.selectedHorizon];
  if (!current) return;
  const byDistrict = new Map(current.areas.map((area) => [area.district, area]));

  for (const [district, [col, row]] of Object.entries(AREA_POSITIONS)) {
    const area = byDistrict.get(district);
    if (!area) continue;

    const rounded = Math.round(area.forecast_cases);
    const level = levelFor(rounded);
    const displayName = DISPLAY_NAMES[district] || district;
    const selected = district === state.selectedDistrict;

    const tile = el("button", {
      className: `tile level-${level}`,
      attrs: {
        type: "button",
        style: `grid-column: ${col}; grid-row: ${row};`,
        "aria-pressed": String(selected),
        "aria-label": `${displayName}: ${rounded} forecast cases`,
      },
    });
    tile.appendChild(el("span", { className: "tile-name", text: displayName }));
    tile.appendChild(el("span", { className: "tile-value", text: String(rounded) }));
    tile.addEventListener("click", () => selectDistrict(district));
    tileMap.appendChild(tile);
  }
}

function selectDistrict(district) {
  state.selectedDistrict = district;
  renderTileMap();
  renderSidePanel();
}

function renderSidePanel() {
  clearChildren(sidePanel);
  const district = state.selectedDistrict;
  const displayName = DISPLAY_NAMES[district] || district;
  const base = state.forecastsByHorizon[START_HORIZON];
  if (!base) return;
  const baseArea = base.areas.find((area) => area.district === district);

  sidePanel.appendChild(el("h2", { text: displayName }));

  if (!baseArea) {
    sidePanel.appendChild(el("p", { text: "No data for this area." }));
    return;
  }

  sidePanel.appendChild(
    el("p", { text: `Reported cases, week of ${base.based_on_week}: ${baseArea.cases_that_week}` })
  );

  const table = el("table");
  const headRow = el("tr", {}, [
    el("th", { text: "Horizon" }),
    el("th", { text: "Week starting" }),
    el("th", { text: "Forecast cases" }),
  ]);
  table.appendChild(el("thead", {}, [headRow]));

  const tbody = el("tbody");
  for (const horizon of HORIZONS) {
    const horizonLabel = `+${horizon} weeks`;
    let weekCell;
    let casesCell;

    if (state.horizonPending[horizon]) {
      weekCell = "loading…";
      casesCell = "loading…";
    } else {
      const forecastsResp = state.forecastsByHorizon[horizon];
      if (!forecastsResp) {
        weekCell = "unavailable";
        casesCell = "unavailable";
      } else {
        const area = forecastsResp.areas.find((a) => a.district === district);
        weekCell = forecastsResp.forecast_week_starting;
        casesCell = area ? String(Math.round(area.forecast_cases)) : "unavailable";
      }
    }

    tbody.appendChild(
      el("tr", {}, [el("td", { text: horizonLabel }), el("td", { text: weekCell }), el("td", { text: casesCell })])
    );
  }
  table.appendChild(tbody);
  sidePanel.appendChild(table);

  sidePanel.appendChild(
    el(
      "p",
      { className: "accuracy-note" },
      [
        document.createTextNode(
          "Average error 15.0 cases per area-week at +4 weeks, 12.1% lower than 'same as this week' " +
            "(MAE, test years 2021–2025). "
        ),
        el("a", { text: "How this was measured", attrs: { href: RESULTS_URL, target: "_blank", rel: "noopener" } }),
      ]
    )
  );

  const limitationsLink = el("a", {
    text: "Limitations",
    attrs: { href: MODEL_CARD_URL, target: "_blank", rel: "noopener" },
  });
  sidePanel.appendChild(el("p", {}, [limitationsLink]));
}

function updateHorizonButtonsAvailability() {
  for (const button of horizonToggle.querySelectorAll("button")) {
    const horizon = Number(button.dataset.weeksAhead);
    button.disabled = state.horizonPending[horizon] || !state.forecastsByHorizon[horizon];
  }
}

function setupHorizonToggle() {
  for (const button of horizonToggle.querySelectorAll("button")) {
    button.addEventListener("click", () => {
      if (button.disabled) return;
      const weeksAhead = Number(button.dataset.weeksAhead);
      state.selectedHorizon = weeksAhead;
      for (const other of horizonToggle.querySelectorAll("button")) {
        other.setAttribute("aria-pressed", String(other === button));
      }
      renderStatusStrip();
      renderWarningBanner();
      renderTileMap();
    });
  }
}

document.getElementById("retry-button").addEventListener("click", loadData);

setupHorizonToggle();
loadData();
