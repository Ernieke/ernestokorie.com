const THEME_KEY = "kalshi_desk_theme_v1";

// Highest-return verified defaults (Balanced Growth: 35c-85c, 4%-11% Net Edge, 1 bet/match)
const BEST_ROI_PARAMS = {
  bankroll: 100.0,
  kelly: 0.50,
  maxPct: 0.06,
  minAsk: 0.35,
  minEdge: 0.04,
  maxEdge: 0.11,
};

function resolveApiBase() {
  const qsApi = new URLSearchParams(window.location.search).get("api");
  if (qsApi) return qsApi.replace(/\/+$/, "");
  if (window.SOCCER_API_URL) return String(window.SOCCER_API_URL).replace(/\/+$/, "");
  return "";
}

const API_BASE = resolveApiBase();
const IS_LOCAL_HOST = /^(localhost|127\.0\.0\.1)$/i.test(window.location.hostname || "");
const LIVE_QUOTES_URL = "https://kalshi-soccer-cron.cold-surf-5387.workers.dev/quotes";

const state = {
  staticMode: false,
  staticRaw: null,
  liveQuotes: null,
  staticBacktests: {},
  selectedLeagues: ["EPL", "La Liga"],
  sharpOnly: false,
  picks: [],
  runnerUps: [],
  backtest: null,
  updatedUtc: "",
  quotesUtc: "",
  sortKey: "close_utc",
  sortAsc: true,
  runnerSortKey: "close_utc",
  runnerSortAsc: true,
  activeTab: "sheetBets",
};

const $ = (id) => document.getElementById(id);

function showToast(msg) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => el.classList.add("hidden"), 2200);
}

function shouldTryApi() {
  return IS_LOCAL_HOST || Boolean(API_BASE);
}

function apiUrl(path) {
  return API_BASE ? `${API_BASE}${path}` : path;
}

async function fetchJsonQuiet(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

function getLeagueKey() {
  return state.selectedLeagues.length === 1
    ? state.selectedLeagues[0].replace(/\s+/g, "_")
    : "ALL";
}

function seriesPriority(series) {
  const s = String(series || "");
  if (s.endsWith("TOTAL")) return 30;
  if (s.endsWith("BTTS")) return 20;
  if (s.endsWith("SPREAD")) return 10;
  return 0;
}

function marketShort(series) {
  const s = String(series || "");
  if (s.endsWith("TOTAL")) return "TOTAL";
  if (s.endsWith("BTTS")) return "BTTS";
  if (s.endsWith("SPREAD")) return "SPREAD";
  return s;
}

function kalshiTakerFee(price) {
  if (price <= 0 || price >= 1) return 0;
  return Math.ceil(0.07 * price * (1 - price) * 100) / 100;
}

function isNoSide(sideLabel) {
  const s = String(sideLabel || "").toUpperCase();
  return s.startsWith("UNDER_") || s === "BTTS_NO" || s.startsWith("NO:");
}

function evaluateStaticSignals(rawPayload, liveQuotesPayload = null) {
  const nowMs = Date.now();
  const qMap = liveQuotesPayload?.quotes || null;
  const rows = (rawPayload?.signals || []).filter((r) => {
    if (!state.selectedLeagues.includes(r.league)) return false;
    const koMs = Date.parse(String(r.close_utc || "").replace(" ", "T") + "Z");
    if (Number.isFinite(koMs) && koMs - nowMs < -300000) return false;
    return true;
  });

  const evaluated = [];
  for (const r of rows) {
    let ask = Number(r.kalshi_ask || 0);
    let fee = Number(r.fee ?? kalshiTakerFee(ask));
    let edge = Number(r.net_edge || 0);
    let sharpOk = String(r.sharp_ok || "n/a");
    let uiText = String(r.kalshi_ui || "");

    if (qMap) {
      const lq = qMap[r.ticker];
      if (!lq) continue; // Market closed or settled on Kalshi
      const liveAsk = isNoSide(r.side) ? lq.no_ask : lq.yes_ask;
      if (liveAsk != null && liveAsk >= 0.03 && liveAsk <= 0.97) {
        ask = Number(liveAsk);
        fee = kalshiTakerFee(ask);
        edge = Math.round((Number(r.p_model || 0) - ask - fee) * 10000) / 10000;
        const book = r.espn_book;
        if (book == null || Number.isNaN(Number(book))) {
          sharpOk = "n/a";
        } else if (Number(book) >= ask) {
          sharpOk = "YES";
        } else if (Number(book) >= ask - 0.01) {
          sharpOk = "NEAR";
        } else {
          sharpOk = "NO";
        }
        uiText = uiText.replace(/\(\d+c\)$/, `(${Math.round(ask * 100)}c)`);
      }
    }

    const maxA = String(r.series || "").endsWith("SPREAD") ? 0.80 : 0.85;
    const inBand = ask >= BEST_ROI_PARAMS.minAsk && ask <= maxA;
    let sig = "PASS";
    if (r.tier === "TIER1_LIVE") {
      if (edge >= BEST_ROI_PARAMS.minEdge && edge <= BEST_ROI_PARAMS.maxEdge && inBand) {
        sig = (sharpOk === "YES" || sharpOk === "NEAR")
          ? "PLAY (SHARP_OK)"
          : (sharpOk === "n/a" ? "PLAY (CONSISTENCY)" : "PLAY (BOOK_DIV)");
      } else if (edge >= BEST_ROI_PARAMS.minEdge && edge <= BEST_ROI_PARAMS.maxEdge) {
        sig = "OUT_OF_BAND";
      } else if (edge > BEST_ROI_PARAMS.maxEdge) {
        sig = "CAP_PASS";
      }
    }
    evaluated.push({ ...r, kalshi_ask: ask, fee, net_edge: edge, sharp_ok: sharpOk, kalshi_ui: uiText, signal: sig });
  }

  const allowed = state.sharpOnly
    ? new Set(["PLAY (SHARP_OK)"])
    : new Set(["PLAY (SHARP_OK)", "PLAY (CONSISTENCY)", "PLAY (BOOK_DIV)"]);

  const plays = evaluated.filter((r) => r.tier === "TIER1_LIVE" && allowed.has(r.signal));
  plays.sort((a, b) => {
    const pDiff = seriesPriority(b.series) - seriesPriority(a.series);
    if (pDiff !== 0) return pDiff;
    const sDiff = (b.signal === "PLAY (SHARP_OK)" ? 1 : 0) - (a.signal === "PLAY (SHARP_OK)" ? 1 : 0);
    if (sDiff !== 0) return sDiff;
    return Number(b.net_edge) - Number(a.net_edge);
  });

  const seen = new Set();
  const picks = [];
  for (const p of plays) {
    const k = `${p.league}|${p.fixture}|${p.close_utc}`;
    if (seen.has(k)) continue;
    seen.add(k);
    picks.push(p);
  }

  const pickKeys = new Set(picks.map((p) => `${p.ticker}|${p.side}`));
  const runnerUps = evaluated
    .filter((r) => !pickKeys.has(`${r.ticker}|${r.side}`) && (r.signal.startsWith("PLAY") || Number(r.net_edge || 0) >= 0.025))
    .sort((a, b) => String(a.close_utc || "").localeCompare(String(b.close_utc || "")) || Number(b.net_edge) - Number(a.net_edge));

  return {
    updated_utc: rawPayload?.updated_utc || "",
    quotes_utc: liveQuotesPayload?.quotes_utc || "",
    picks,
    runnerUps,
  };
}

function buildApiQuery() {
  return new URLSearchParams({
    bankroll: BEST_ROI_PARAMS.bankroll,
    kelly: BEST_ROI_PARAMS.kelly,
    max_pct: BEST_ROI_PARAMS.maxPct,
    min_ask: BEST_ROI_PARAMS.minAsk,
    min_edge: BEST_ROI_PARAMS.minEdge,
    max_edge: BEST_ROI_PARAMS.maxEdge,
    sharp_only: state.sharpOnly,
    leagues: state.selectedLeagues.join(","),
  }).toString();
}

async function loadData(forceStaticReload = false) {
  let apiScan = null;
  let apiBt = null;

  if (!state.staticMode && shouldTryApi()) {
    try {
      const q = buildApiQuery();
      const [sRes, bRes] = await Promise.all([
        fetch(apiUrl(`/api/scan?${q}`)),
        fetch(apiUrl(`/api/backtest?leagues=${encodeURIComponent(state.selectedLeagues.join(","))}`)),
      ]);
      if (!sRes.ok) throw new Error("API unavailable");
      apiScan = await sRes.json();
      apiBt = bRes.ok ? await bRes.json() : null;
    } catch {
      state.staticMode = true;
    }
  } else {
    state.staticMode = true;
  }

  if (!state.staticMode && apiScan) {
    state.picks = apiScan.picks || [];
    state.updatedUtc = apiScan.updated_utc || "";
    state.backtest = apiBt;
    const seen = new Set(state.picks.map((p) => `${p.ticker}|${p.side}`));
    const alts = [];
    for (const p of state.picks) {
      for (const a of (p.alternatives || [])) {
        if (!seen.has(`${a.ticker}|${a.side}`)) {
          seen.add(`${a.ticker}|${a.side}`);
          alts.push(a);
        }
      }
    }
    state.runnerUps = alts.sort(
      (a, b) => String(a.close_utc || "").localeCompare(String(b.close_utc || "")) || Number(b.net_edge) - Number(a.net_edge)
    );
  } else {
    const lkey = getLeagueKey();
    const ts = Date.now();
    if (forceStaticReload || !state.staticRaw) {
      const rawUrl = `https://raw.githubusercontent.com/Ernieke/ernestokorie.com/main/soccer/data/raw_signals.json?t=${ts}`;
      const [localRes, ghRes, qRes] = await Promise.allSettled([
        fetchJsonQuiet(`./data/raw_signals.json?t=${ts}`),
        fetchJsonQuiet(rawUrl),
        fetchJsonQuiet(`${LIVE_QUOTES_URL}?t=${ts}`),
      ]);
      const cand = [localRes, ghRes]
        .filter((x) => x.status === "fulfilled" && x.value?.updated_utc)
        .map((x) => x.value)
        .sort((a, b) => String(b.updated_utc).localeCompare(String(a.updated_utc)));
      state.staticRaw = cand[0] || (localRes.status === "fulfilled" ? localRes.value : ghRes.value);
      if (qRes.status === "fulfilled" && qRes.value?.quotes) {
        state.liveQuotes = qRes.value;
      }
    } else if (!state.liveQuotes) {
      try {
        state.liveQuotes = await fetchJsonQuiet(`${LIVE_QUOTES_URL}?t=${ts}`);
      } catch {}
    }
    if (!state.staticBacktests[lkey]) {
      state.staticBacktests[lkey] = await fetchJsonQuiet(`./data/backtest_${lkey}.json`);
    }
    const ev = evaluateStaticSignals(state.staticRaw, state.liveQuotes);
    state.picks = ev.picks;
    state.runnerUps = ev.runnerUps;
    state.updatedUtc = ev.updated_utc;
    state.quotesUtc = ev.quotes_utc || "";
    state.backtest = state.staticBacktests[lkey];
  }

  renderAll();
}

function pctStr(v) {
  return v == null || Number.isNaN(Number(v)) ? "—" : `${(Number(v) * 100).toFixed(1)}%`;
}

function askStr(v) {
  return v == null ? "—" : `${Math.round(Number(v) * 100)}¢`;
}

function confirmPill(sig) {
  if (sig === "PLAY (SHARP_OK)") return `<span class="pill pill-green">Book Agrees</span>`;
  if (sig === "PLAY (CONSISTENCY)") return `<span class="pill pill-amber">Model Only</span>`;
  if (sig === "PLAY (BOOK_DIV)") return `<span class="pill pill-red">Book Div</span>`;
  if (sig === "OUT_OF_BAND") return `<span class="pill pill-gray">Out of Ask Band</span>`;
  if (sig === "CAP_PASS") return `<span class="pill pill-gray">&gt;11% Edge Cap</span>`;
  return `<span class="pill pill-gray">${sig || "PASS"}</span>`;
}

function formatBetAction(uiText) {
  const txt = String(uiText || "").replace(/\s*\(\d+c\)$/, "");
  const parts = txt.split("->");
  if (parts.length !== 2) return txt;
  const side = parts[1].replace(/Click\s*/i, "").trim();
  const cls = side.toUpperCase() === "NO" ? "pill-green" : "pill-amber";
  return `${parts[0].trim()} &rarr; <span class="pill ${cls}">${side}</span>`;
}

function sortRows(list, k, asc) {
  const dir = asc ? 1 : -1;
  return [...list].sort((a, b) => {
    const va = a[k] ?? "";
    const vb = b[k] ?? "";
    let cmp = 0;
    if (typeof va === "number" || typeof vb === "number") {
      cmp = (Number(va || -999) - Number(vb || -999)) * dir;
    } else {
      cmp = String(va).localeCompare(String(vb)) * dir;
    }
    return cmp || Number(b.net_edge || 0) - Number(a.net_edge || 0);
  });
}

function updateSortHeaders(tableSel, key, asc) {
  document.querySelectorAll(`${tableSel} thead th[data-sort]`).forEach((th) => {
    const active = th.dataset.sort === key;
    th.classList.toggle("sorted", active);
    th.dataset.dir = active ? (asc ? "▲" : "▼") : "";
  });
}

function renderBetsTable() {
  const rows = sortRows(state.picks, state.sortKey, state.sortAsc);
  $("tabBetsCount").textContent = rows.length;
  updateSortHeaders("#betsTable", state.sortKey, state.sortAsc);

  if (!rows.length) {
    $("betsTbody").innerHTML = `<tr><td colspan="13" class="empty-cell">No active EPL / La Liga bets currently pass 35¢–85¢ &amp; 4%–11% net edge.</td></tr>`;
    return;
  }

  $("betsTbody").innerHTML = rows.map((p, idx) => {
    const notes = p.lineup && p.lineup !== "pre-lineup"
      ? `${p.lineup} · ${p.inj_notes || ""}`
      : (p.inj_notes && p.inj_notes !== "no-api" ? p.inj_notes : "—");
    return `
      <tr>
        <td class="gutter-col">${idx + 1}</td>
        <td class="mono">${p.kickoff_et || "—"}</td>
        <td>${p.league}</td>
        <td class="cell-strong">${p.fixture}</td>
        <td class="mono">${marketShort(p.series)}</td>
        <td>${formatBetAction(p.kalshi_ui)}</td>
        <td class="num">${askStr(p.kalshi_ask)}</td>
        <td class="num">${pctStr(p.p_model)}</td>
        <td class="num cell-muted">${pctStr(p.espn_book)}</td>
        <td class="num cell-pos">+${(Number(p.net_edge) * 100).toFixed(1)}%</td>
        <td>${confirmPill(p.signal)}</td>
        <td class="cell-notes" title="${notes}">${notes}</td>
        <td><span class="ticker-copy" onclick="copyTicker('${p.ticker}')">${p.ticker}</span></td>
      </tr>
    `;
  }).join("");
}

function renderRunnerUpsTable() {
  const rows = sortRows(state.runnerUps || [], state.runnerSortKey, state.runnerSortAsc);
  $("tabRunnerCount").textContent = rows.length;
  updateSortHeaders("#runnerUpsTable", state.runnerSortKey, state.runnerSortAsc);
  if (!rows.length) {
    $("runnerUpsTbody").innerHTML = `<tr><td colspan="12" class="empty-cell">No secondary contracts &ge;2.5% edge right now.</td></tr>`;
    return;
  }
  $("runnerUpsTbody").innerHTML = rows.map((r, idx) => `
    <tr>
      <td class="gutter-col">${idx + 1}</td>
      <td class="mono">${r.kickoff_et || "—"}</td>
      <td>${r.league}</td>
      <td class="cell-strong">${r.fixture}</td>
      <td class="mono">${marketShort(r.series)}</td>
      <td>${formatBetAction(r.kalshi_ui || r.side)}</td>
      <td class="num">${askStr(r.kalshi_ask)}</td>
      <td class="num">${pctStr(r.p_model)}</td>
      <td class="num cell-muted">${pctStr(r.espn_book)}</td>
      <td class="num ${Number(r.net_edge) >= 0.04 ? "cell-pos" : "cell-muted"}">+${(Number(r.net_edge) * 100).toFixed(1)}%</td>
      <td>${r.reason_tag ? `<span class="pill pill-gray">${r.reason_tag}</span>` : confirmPill(r.signal)}</td>
      <td><span class="ticker-copy" onclick="copyTicker('${r.ticker}')">${r.ticker}</span></td>
    </tr>
  `).join("");
}

function renderBacktestTables() {
  const bt = state.backtest;
  if (!bt) return;
  $("btLeagueTbody").innerHTML = (bt.by_league || []).map((r) => `
    <tr>
      <td class="cell-strong">${r.league}</td>
      <td class="num">${r.quotes.toLocaleString()}</td>
      <td class="num ${r.brier <= r.mkt_brier ? "cell-pos" : ""}">${r.brier.toFixed(4)}</td>
      <td class="num cell-muted">${r.mkt_brier.toFixed(4)}</td>
      <td class="num">${r.bets}</td>
      <td class="num">${r.wr_pct}%</td>
      <td class="num ${r.roi_pct >= 0 ? "cell-pos" : "cell-neg"}">${r.roi_pct >= 0 ? "+" : ""}${r.roi_pct}%</td>
    </tr>
  `).join("");

  $("btLineTbody").innerHTML = (bt.by_line || []).map((r) => `
    <tr>
      <td class="cell-strong">O/U ${r.line}</td>
      <td class="num">${Number(r.quotes || 0).toLocaleString()}</td>
      <td class="num ${r.brier <= r.mkt_brier ? "cell-pos" : ""}">${Number(r.brier || 0).toFixed(4)}</td>
      <td class="num cell-muted">${Number(r.mkt_brier || 0).toFixed(4)}</td>
      <td class="num">${r.bets}</td>
      <td class="num">${r.wr_pct}%</td>
      <td class="num ${r.roi_pct >= 0 ? "cell-pos" : "cell-neg"}">${r.roi_pct >= 0 ? "+" : ""}${r.roi_pct}%</td>
    </tr>
  `).join("");
}

function renderHeaderSummary() {
  const mStr = state.updatedUtc ? `Model ${state.updatedUtc.slice(0, 16).replace("T", " ")} UTC` : "Live";
  const qStr = state.quotesUtc ? ` · Kalshi ${state.quotesUtc.slice(11, 16)} UTC` : "";
  $("lastUpdatedBadge").textContent = `${mStr}${qStr}`;

  const avgEdge = state.picks.length
    ? state.picks.reduce((s, p) => s + Number(p.net_edge || 0), 0) / state.picks.length
    : 0;
  const p5 = state.backtest?.portfolio_5k;
  const ov = state.backtest?.overall;
  const btSummary = p5 && ov
    ? ` · Hist ROI +${p5["roi%"]}% (${p5["wr%"]}% WR) · Brier ${ov.ens_brier}`
    : "";
  $("kpiSummaryStrip").textContent = `Picks: ${state.picks.length} · Avg Edge: +${(avgEdge * 100).toFixed(1)}%${btSummary}`;
}

function renderAll() {
  renderHeaderSummary();
  renderBetsTable();
  renderRunnerUpsTable();
  renderBacktestTables();
}

window.copyTicker = async (ticker) => {
  try {
    await navigator.clipboard.writeText(ticker);
    showToast(`Copied ${ticker}`);
  } catch {
    showToast(ticker);
  }
};

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem(THEME_KEY, theme);
}

function bindEvents() {
  document.querySelectorAll("#leagueFilterGroup .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#leagueFilterGroup .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.selectedLeagues = btn.dataset.leagues.split(",");
      loadData(false);
    });
  });

  $("sharpOnlyToggle").addEventListener("change", () => {
    state.sharpOnly = $("sharpOnlyToggle").checked;
    loadData(false);
  });

  $("refreshBtn").addEventListener("click", async () => {
    const b = $("refreshBtn");
    b.disabled = true;
    b.textContent = "Syncing...";
    try {
      if (!state.staticMode && shouldTryApi()) {
        await fetch(apiUrl("/api/refresh"), { method: "POST" });
      }
      await loadData(true);
      showToast(state.staticMode ? "Reloaded latest 30m GitHub snapshot." : "Refreshed live Kalshi + ESPN + FPL.");
    } finally {
      b.disabled = false;
      b.textContent = "Refresh";
    }
  });

  $("themeToggleBtn").addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme") || "light";
    applyTheme(cur === "light" ? "dark" : "light");
  });

  document.querySelectorAll("#betsTable thead th[data-sort]").forEach((th) => {
    th.addEventListener("click", () => {
      const k = th.dataset.sort;
      if (state.sortKey === k) {
        state.sortAsc = !state.sortAsc;
      } else {
        state.sortKey = k;
        state.sortAsc = k === "close_utc" || k === "fixture" || k === "league";
      }
      renderBetsTable();
    });
  });

  document.querySelectorAll("#runnerUpsTable thead th[data-sort]").forEach((th) => {
    th.addEventListener("click", () => {
      const k = th.dataset.sort;
      if (state.runnerSortKey === k) {
        state.runnerSortAsc = !state.runnerSortAsc;
      } else {
        state.runnerSortKey = k;
        state.runnerSortAsc = k === "close_utc" || k === "fixture" || k === "league";
      }
      renderRunnerUpsTable();
    });
  });

  document.querySelectorAll(".sheet-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".sheet-tab").forEach((t) => t.classList.remove("active"));
      tab.classList.add("active");
      const target = tab.dataset.tab;
      document.querySelectorAll(".sheet-panel").forEach((p) => p.classList.toggle("hidden", p.id !== target));
    });
  });
}

(async function init() {
  if (!IS_LOCAL_HOST) {
    $("homeSiteLink")?.classList.remove("hidden");
  }
  applyTheme(localStorage.getItem(THEME_KEY) || "light");
  bindEvents();
  await loadData(false);
})();
