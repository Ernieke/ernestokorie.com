const LAYOUT_KEY = "kalshi_desk_layout_v2";
const THEME_KEY = "kalshi_desk_theme_v1";
const JOURNAL_KEY = "kalshi_desk_journal_v1";

function resolveApiBase() {
  const qsApi = new URLSearchParams(window.location.search).get("api");
  if (qsApi) {
    localStorage.setItem("soccer_api_url", qsApi.replace(/\/+$/, ""));
    return qsApi.replace(/\/+$/, "");
  }
  if (window.SOCCER_API_URL) return String(window.SOCCER_API_URL).replace(/\/+$/, "");
  const saved = localStorage.getItem("soccer_api_url");
  if (saved) return saved.replace(/\/+$/, "");
  return "";
}

const API_BASE = resolveApiBase();
const IS_LOCAL_HOST = /^(localhost|127\.0\.0\.1)$/i.test(window.location.hostname || "");

const state = {
  staticMode: false,
  staticConfig: null,
  staticRaw: null,
  staticMcPresets: null,
  staticBacktests: {},
  presets: {},
  presetStats: {},
  allLeagues: ["EPL", "La Liga"],
  selectedLeagues: ["EPL", "La Liga"],
  activePreset: "high_win_rate",
  bankroll: 50.0,
  kelly: 0.50,
  maxPct: 0.08,
  minAsk: 0.48,
  minEdge: 0.04,
  maxEdge: 0.11,
  sharpOnly: false,
  scanData: null,
  mcData: null,
  backtest: null,
  journal: null,
  floatingTrades: new Map(), // ticker -> { pick, x, y, z, customStake }
  topZ: 70,
};

const $ = (id) => document.getElementById(id);

function showToast(msg) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => el.classList.add("hidden"), 2800);
}

function pct(v) {
  return v == null ? "—" : `${(Number(v) * 100).toFixed(1)}%`;
}

function fmtSignedUsd(v) {
  const n = Number(v || 0);
  return `${n >= 0 ? "+" : "-"}$${Math.abs(n).toFixed(2)}`;
}

function fmtSignedPct(v) {
  const n = Number(v || 0);
  return `${n >= 0 ? "+" : ""}${n.toFixed(1)}%`;
}

function signalBadge(sig) {
  if (sig === "PLAY (SHARP_OK)") return `<span class="badge badge-green">DraftKings Agrees</span>`;
  if (sig === "PLAY (CONSISTENCY)") return `<span class="badge badge-muted">High-Win Band</span>`;
  if (sig === "PLAY (BOOK_DIV)") return `<span class="badge badge-amber">Model Only</span>`;
  return `<span class="badge badge-muted">${sig}</span>`;
}

/* ============================================================================
   THEME & MODULAR DRAG-AND-DROP WORKSPACE LAYOUT
============================================================================ */
function applyTheme(theme) {
  const t = theme === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", t);
  localStorage.setItem(THEME_KEY, t);
  $("themeToggleBtn").textContent = t === "dark" ? "Light Mode" : "Dark Mode";
  if (state.mcData?.long_term?.fan_curve) {
    drawFanChart(state.mcData.long_term.fan_curve);
  }
}

function saveWorkspaceLayout() {
  const grid = $("workspaceGrid");
  const windows = [...grid.querySelectorAll(".desk-window")].map((w) => ({
    id: w.dataset.windowId,
    span2: w.classList.contains("span-2"),
    collapsed: w.classList.contains("collapsed"),
  }));
  localStorage.setItem(LAYOUT_KEY, JSON.stringify(windows));
}

function loadWorkspaceLayout() {
  const raw = localStorage.getItem(LAYOUT_KEY);
  if (!raw) return;
  try {
    const saved = JSON.parse(raw);
    const grid = $("workspaceGrid");
    saved.forEach((cfg) => {
      const el = grid.querySelector(`[data-window-id="${cfg.id}"]`);
      if (!el) return;
      el.classList.toggle("span-2", Boolean(cfg.span2));
      el.classList.toggle("collapsed", Boolean(cfg.collapsed));
      const spanBtn = el.querySelector('[data-action="span"]');
      if (spanBtn) spanBtn.textContent = cfg.span2 ? "Full Width" : "Half Width";
      const colBtn = el.querySelector('[data-action="collapse"]');
      if (colBtn) colBtn.textContent = cfg.collapsed ? "+" : "–";
      grid.appendChild(el);
    });
  } catch {
    localStorage.removeItem(LAYOUT_KEY);
  }
}

function initWorkspaceDragAndDrop() {
  const grid = $("workspaceGrid");
  let draggedWin = null;

  grid.querySelectorAll(".desk-window").forEach((win) => {
    const header = win.querySelector(".win-header");
    header.addEventListener("mousedown", (e) => {
      if (e.target.closest("button")) return;
      win.setAttribute("draggable", "true");
    });
    win.addEventListener("mouseup", () => win.setAttribute("draggable", "false"));

    win.addEventListener("dragstart", (e) => {
      draggedWin = win;
      win.classList.add("dragging");
      e.dataTransfer.effectAllowed = "move";
      e.dataTransfer.setData("text/plain", win.dataset.windowId);
    });

    win.addEventListener("dragend", () => {
      win.classList.remove("dragging");
      win.setAttribute("draggable", "false");
      grid.querySelectorAll(".desk-window").forEach((w) => w.classList.remove("drag-over"));
      draggedWin = null;
      saveWorkspaceLayout();
    });

    win.addEventListener("dragover", (e) => {
      if (!draggedWin || draggedWin === win) return;
      e.preventDefault();
      win.classList.add("drag-over");
    });

    win.addEventListener("dragleave", () => win.classList.remove("drag-over"));

    win.addEventListener("drop", (e) => {
      e.preventDefault();
      win.classList.remove("drag-over");
      if (!draggedWin || draggedWin === win) return;
      const children = [...grid.children];
      const dragIdx = children.indexOf(draggedWin);
      const dropIdx = children.indexOf(win);
      if (dragIdx < dropIdx) {
        grid.insertBefore(draggedWin, win.nextSibling);
      } else {
        grid.insertBefore(draggedWin, win);
      }
      saveWorkspaceLayout();
      showToast("Workspace window order saved.");
    });

    win.querySelectorAll(".win-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const act = btn.dataset.action;
        if (act === "span") {
          const isFull = win.classList.toggle("span-2");
          btn.textContent = isFull ? "Full Width" : "Half Width";
          saveWorkspaceLayout();
          if (win.dataset.windowId === "montecarlo" && state.mcData?.long_term?.fan_curve) {
            drawFanChart(state.mcData.long_term.fan_curve);
          }
        } else if (act === "collapse") {
          const isCollapsed = win.classList.toggle("collapsed");
          btn.textContent = isCollapsed ? "+" : "–";
          saveWorkspaceLayout();
        }
      });
    });
  });

  $("resetLayoutBtn").addEventListener("click", () => {
    localStorage.removeItem(LAYOUT_KEY);
    const defaultOrder = ["strategy", "trades", "montecarlo", "journal"];
    defaultOrder.forEach((id) => {
      const el = grid.querySelector(`[data-window-id="${id}"]`);
      if (!el) return;
      el.classList.add("span-2");
      el.classList.remove("collapsed");
      el.querySelector('[data-action="span"]').textContent = "Full Width";
      el.querySelector('[data-action="collapse"]').textContent = "–";
      grid.appendChild(el);
    });
    showToast("Workspace layout reset to default.");
  });
}

/* ============================================================================
   STATIC SNAPSHOT & CLIENT-SIDE QUANT ENGINE (GitHub Pages $0 Fallback)
============================================================================ */
function apiUrl(path) {
  return API_BASE ? `${API_BASE}${path}` : path;
}

function shouldTryApi() {
  return IS_LOCAL_HOST || Boolean(API_BASE);
}

function seriesPriority(series) {
  const s = String(series || "");
  if (s.endsWith("TOTAL")) return 30;
  if (s.endsWith("BTTS")) return 20;
  if (s.endsWith("SPREAD")) return 10;
  return 0;
}

function fractionalKellyStake(p, ask, fee, bankroll, kellyFrac, maxPct) {
  const cost = Number(ask) + Number(fee);
  if (cost <= 0 || cost >= 1 || bankroll <= 0) return 0;
  const b = (1 - cost) / cost;
  const fStar = (p * (b + 1) - 1) / b;
  if (fStar <= 0) return 0;
  return Math.round(Math.min(bankroll * maxPct, bankroll * kellyFrac * fStar) * 100) / 100;
}

function simulateSlateClient(picks, bankroll, nSims = 3000) {
  const valid = [];
  for (const r of picks) {
    const pModel = Number(r.p_model || 0);
    const ask = Number(r.kalshi_ask || 0);
    const fee = Number(r.fee ?? 0.02);
    const cost = ask + fee;
    if (cost <= 0 || cost >= 1 || pModel <= 0) continue;
    const contracts = Number(r.contracts || 0);
    const stake = Number(r.stake_usd || 0);
    let risked = 0;
    let payout = 0;
    if (contracts > 0) {
      risked = contracts * cost;
      payout = contracts;
    } else if (stake > 0) {
      risked = stake;
      payout = stake / cost;
    } else {
      continue;
    }
    valid.push({ p: Math.min(0.995, Math.max(0.005, pModel)), risked, payout });
  }
  if (!valid.length || bankroll <= 0) {
    return {
      n_picks: 0, total_risked: 0, expected_profit_usd: 0, expected_roi_on_risk_pct: 0,
      expected_bankroll_pct: 0, prob_profit_pct: 0, p10_bankroll: Math.round(bankroll * 100) / 100,
      p25_bankroll: Math.round(bankroll * 100) / 100, p50_bankroll: Math.round(bankroll * 100) / 100,
      p75_bankroll: Math.round(bankroll * 100) / 100, p90_bankroll: Math.round(bankroll * 100) / 100,
      p10_ret_pct: 0, p50_ret_pct: 0, p90_ret_pct: 0, mean_end_bankroll: Math.round(bankroll * 100) / 100,
      histogram: [],
    };
  }
  let seed = 42;
  const rand = () => {
    seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const totalRisked = valid.reduce((s, v) => s + v.risked, 0);
  const expProfit = valid.reduce((s, v) => s + (v.p * v.payout - v.risked), 0);
  const ends = new Float64Array(nSims);
  let winsCount = 0;
  for (let i = 0; i < nSims; i++) {
    let won = 0;
    for (const v of valid) {
      if (rand() < v.p) won += v.payout;
    }
    const eb = Math.max(0, bankroll + won - totalRisked);
    ends[i] = eb;
    if (eb > bankroll) winsCount++;
  }
  const sorted = Float64Array.from(ends).sort();
  const q = (pctVal) => sorted[Math.min(nSims - 1, Math.floor((pctVal / 100) * (nSims - 1)))];
  const p10 = q(10), p25 = q(25), p50 = q(50), p75 = q(75), p90 = q(90);
  const meanEnd = ends.reduce((s, x) => s + x, 0) / nSims;
  const lo = sorted[0], hi = sorted[nSims - 1];
  const step = Math.max(1e-5, (hi + 1e-6 - lo) / 7);
  const counts = new Array(7).fill(0);
  for (const eb of ends) {
    const idx = Math.min(6, Math.max(0, Math.floor((eb - lo) / step)));
    counts[idx]++;
  }
  const histogram = counts.map((cnt, idx) => {
    const a = lo + idx * step, b = lo + (idx + 1) * step;
    const mid = 0.5 * (a + b);
    return {
      label: `$${Math.round(a)}–$${Math.round(b)}`,
      pct: Math.round((cnt / nSims) * 1000) / 10,
      is_profit: mid >= bankroll,
    };
  });
  const retPct = (v) => (bankroll > 0 ? Math.round(((v - bankroll) / bankroll) * 1000) / 10 : 0);
  return {
    n_picks: valid.length,
    total_risked: Math.round(totalRisked * 100) / 100,
    expected_profit_usd: Math.round(expProfit * 100) / 100,
    expected_roi_on_risk_pct: totalRisked > 0 ? Math.round((expProfit / totalRisked) * 1000) / 10 : 0,
    expected_bankroll_pct: bankroll > 0 ? Math.round((expProfit / bankroll) * 1000) / 10 : 0,
    prob_profit_pct: Math.round((winsCount / nSims) * 1000) / 10,
    p10_bankroll: Math.round(p10 * 100) / 100,
    p25_bankroll: Math.round(p25 * 100) / 100,
    p50_bankroll: Math.round(p50 * 100) / 100,
    p75_bankroll: Math.round(p75 * 100) / 100,
    p90_bankroll: Math.round(p90 * 100) / 100,
    p10_ret_pct: retPct(p10),
    p50_ret_pct: retPct(p50),
    p90_ret_pct: retPct(p90),
    mean_end_bankroll: Math.round(meanEnd * 100) / 100,
    histogram,
  };
}

function evaluateStaticScan(rawPayload) {
  const rows = (rawPayload?.signals || []).filter((r) => state.selectedLeagues.includes(r.league));
  const evaluated = rows.map((r) => {
    const pSide = Number(r.p_model || 0);
    const ask = Number(r.kalshi_ask || 0);
    const fee = Number(r.fee ?? 0.02);
    const edge = Number(r.net_edge || 0);
    const sharpOk = String(r.sharp_ok || "n/a");
    const maxA = String(r.series || "").endsWith("SPREAD") ? 0.80 : 0.85;
    const inBand = ask >= state.minAsk && ask <= maxA;
    const stake = fractionalKellyStake(pSide, ask, fee, state.bankroll, state.kelly, state.maxPct);
    const contracts = stake > 0 ? Math.floor(stake / (ask + fee)) : 0;
    let sig = "PASS";
    if (r.tier === "TIER1_LIVE") {
      if (edge >= state.minEdge && edge <= state.maxEdge && inBand) {
        sig = (sharpOk === "YES" || sharpOk === "NEAR") ? "PLAY (SHARP_OK)" : (sharpOk === "n/a" ? "PLAY (CONSISTENCY)" : "PLAY (BOOK_DIV)");
      } else if (edge >= state.minEdge && edge <= state.maxEdge) {
        sig = "OUT_OF_BAND";
      } else if (edge > state.maxEdge) {
        sig = "CAP_PASS";
      }
    }
    return { ...r, stake_usd: stake, contracts, signal: sig };
  });

  const allowed = state.sharpOnly ? new Set(["PLAY (SHARP_OK)"]) : new Set(["PLAY (SHARP_OK)", "PLAY (CONSISTENCY)", "PLAY (BOOK_DIV)"]);
  const plays = evaluated.filter((r) => r.tier === "TIER1_LIVE" && allowed.has(r.signal));
  plays.sort((a, b) => {
    const pDiff = seriesPriority(b.series) - seriesPriority(a.series);
    if (pDiff !== 0) return pDiff;
    const sDiff = (b.signal === "PLAY (SHARP_OK)" ? 1 : 0) - (a.signal === "PLAY (SHARP_OK)" ? 1 : 0);
    if (sDiff !== 0) return sDiff;
    return Number(b.net_edge) - Number(a.net_edge);
  });

  const seenMatches = new Set();
  const picks = [];
  for (const p of plays) {
    const k = `${p.league}|${p.fixture}|${p.close_utc}`;
    if (seenMatches.has(k)) continue;
    seenMatches.add(k);
    picks.push({ ...p });
  }
  picks.sort((a, b) => String(a.close_utc).localeCompare(String(b.close_utc)) || Number(b.net_edge) - Number(a.net_edge));

  const byMatch = new Map();
  for (const r of evaluated) {
    const k = `${r.league}|${r.fixture}|${r.close_utc}`;
    if (!byMatch.has(k)) byMatch.set(k, []);
    byMatch.get(k).push(r);
  }
  for (const p of picks) {
    const k = `${p.league}|${p.fixture}|${p.close_utc}`;
    const alts = [];
    for (const r of (byMatch.get(k) || [])) {
      if (r.ticker === p.ticker && r.side === p.side) continue;
      const sig = String(r.signal || "");
      const edge = Number(r.net_edge || 0);
      const askC = Math.round(Number(r.kalshi_ask || 0) * 100);
      if (!(sig.startsWith("PLAY") || sig === "OUT_OF_BAND" || sig === "CAP_PASS" || edge >= 0.025)) continue;
      let rank = 3, tag = "Near Gate", desc = `Below ${(state.minEdge * 100).toFixed(1)}% edge floor`;
      if (sig.startsWith("PLAY")) { rank = 0; tag = "Backup Play"; desc = "Qualified play — lower series/edge priority"; }
      else if (sig === "OUT_OF_BAND") { rank = 1; tag = `Ask ${askC}c`; desc = `Outside ${Math.round(state.minAsk * 100)}c min price filter`; }
      else if (sig === "CAP_PASS") { rank = 2; tag = "Over Max Edge"; desc = `Above ${(state.maxEdge * 100).toFixed(1)}% suspicious cap`; }
      alts.push({ rank, edge, item: { ...r, reason_tag: tag, reason_desc: desc } });
    }
    alts.sort((a, b) => a.rank - b.rank || b.edge - a.edge);
    p.alternatives = alts.slice(0, 6).map((x) => x.item);
  }

  return {
    updated_utc: rawPayload?.updated_utc || "",
    static_mode: true,
    picks,
    slate_mc: simulateSlateClient(picks, state.bankroll),
    counts: { picks: picks.length, scanned_contracts: rows.length },
  };
}

function getLeagueKey() {
  if (state.selectedLeagues.length === 1) {
    return state.selectedLeagues[0].replace(/\s+/g, "_");
  }
  return "ALL";
}

function scaleLongTermMc(presetLt, bankroll) {
  if (!presetLt) return null;
  const factor = Math.max(0.05, Number(bankroll || 50) / 50.0);
  const scaledHorizons = {};
  for (const [k, h] of Object.entries(presetLt.horizons || {})) {
    scaledHorizons[k] = {
      ...h,
      p10_bankroll: Math.round(Number(h.p10_bankroll ?? 0) * factor * 100) / 100,
      p50_bankroll: Math.round(Number(h.p50_bankroll ?? 0) * factor * 100) / 100,
      p90_bankroll: Math.round(Number(h.p90_bankroll ?? 0) * factor * 100) / 100,
    };
  }
  const scaledFan = (presetLt.fan_curve || []).map((pt) => ({
    ...pt,
    p10: Math.round(pt.p10 * factor * 100) / 100,
    p25: Math.round(pt.p25 * factor * 100) / 100,
    p50: Math.round(pt.p50 * factor * 100) / 100,
    p75: Math.round(pt.p75 * factor * 100) / 100,
    p90: Math.round(pt.p90 * factor * 100) / 100,
  }));
  return { ...presetLt, horizons: scaledHorizons, fan_curve: scaledFan };
}

function loadStaticJournal() {
  let bets = [];
  try { bets = JSON.parse(localStorage.getItem(JOURNAL_KEY) || "[]"); } catch { bets = []; }
  const open = bets.filter((b) => b.status === "OPEN");
  const settled = bets.filter((b) => b.status === "WON" || b.status === "LOST");
  const wins = settled.filter((b) => b.status === "WON").length;
  const losses = settled.filter((b) => b.status === "LOST").length;
  const openExp = open.reduce((s, b) => s + Number(b.stake_usd || 0), 0);
  const settledStake = settled.reduce((s, b) => s + Number(b.stake_usd || 0), 0);
  const realizedPnl = settled.reduce((s, b) => s + Number(b.pnl_usd || 0), 0);
  return {
    bets,
    summary: {
      total_logged: bets.length,
      open_count: open.length,
      open_exposure_usd: Math.round(openExp * 100) / 100,
      settled_count: settled.length,
      wins,
      losses,
      win_rate_pct: settled.length ? Math.round((wins / settled.length) * 1000) / 10 : 0,
      realized_pnl_usd: Math.round(realizedPnl * 100) / 100,
      realized_roi_pct: settledStake > 0 ? Math.round((realizedPnl / settledStake) * 1000) / 10 : 0,
    },
  };
}

function saveStaticJournalBets(bets) {
  localStorage.setItem(JOURNAL_KEY, JSON.stringify(bets));
}

async function fetchJsonQuiet(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

/* ============================================================================
   DATA FETCHING
============================================================================ */
async function loadConfig() {
  const leaguesParam = state.selectedLeagues.join(",");
  let cfg = null;
  if (shouldTryApi()) {
    try {
      cfg = await fetchJsonQuiet(apiUrl(`/api/config?leagues=${encodeURIComponent(leaguesParam)}`));
      state.staticMode = false;
    } catch {
      state.staticMode = true;
    }
  } else {
    state.staticMode = true;
  }
  if (state.staticMode) {
    if (!state.staticConfig) {
      state.staticConfig = await fetchJsonQuiet("./data/config.json");
    }
    cfg = state.staticConfig[getLeagueKey()] || state.staticConfig.ALL || state.staticConfig;
  }
  state.presets = cfg.presets || {};
  state.presetStats = cfg.preset_stats || {};
  if (cfg.leagues?.length) state.allLeagues = cfg.leagues;
  renderPresetCards();
  renderLeaguePills();
}

function buildFilterQuery() {
  return new URLSearchParams({
    bankroll: state.bankroll,
    kelly: state.kelly,
    max_pct: state.maxPct,
    min_ask: state.minAsk,
    min_edge: state.minEdge,
    max_edge: state.maxEdge,
    sharp_only: state.sharpOnly,
    leagues: state.selectedLeagues.join(","),
  }).toString();
}

async function fetchScanAndMonteCarlo() {
  if (!state.staticMode && shouldTryApi()) {
    try {
      const q = buildFilterQuery();
      const [scanRes, mcRes, btRes] = await Promise.all([
        fetch(apiUrl(`/api/scan?${q}`)),
        fetch(apiUrl(`/api/montecarlo?${q}`)),
        fetch(apiUrl(`/api/backtest?leagues=${encodeURIComponent(state.selectedLeagues.join(","))}`)),
      ]);
      if (!scanRes.ok) throw new Error("API down");
      state.scanData = await scanRes.json();
      if (mcRes.ok) state.mcData = await mcRes.json();
      if (btRes.ok) {
        state.backtest = await btRes.json();
        renderBacktestProof();
      }
      renderScanViews();
      renderMonteCarlo();
      refreshOpenFloatingWindows();
      return;
    } catch {
      state.staticMode = true;
    }
  }

  const lkey = getLeagueKey();
  if (!state.staticRaw) state.staticRaw = await fetchJsonQuiet(`./data/raw_signals.json?t=${Date.now()}`);
  if (!state.staticMcPresets) state.staticMcPresets = await fetchJsonQuiet("./data/mc_presets.json");
  if (!state.staticBacktests[lkey]) state.staticBacktests[lkey] = await fetchJsonQuiet(`./data/backtest_${lkey}.json`);

  state.scanData = evaluateStaticScan(state.staticRaw);
  const presetKey = state.presets[state.activePreset] ? state.activePreset : "high_win_rate";
  const ltBase = (state.staticMcPresets[lkey] || state.staticMcPresets.ALL || {})[presetKey];
  state.mcData = {
    slate: state.scanData.slate_mc,
    long_term: scaleLongTermMc(ltBase, state.bankroll),
  };
  state.backtest = state.staticBacktests[lkey];
  renderBacktestProof();
  renderScanViews();
  renderMonteCarlo();
  refreshOpenFloatingWindows();
}

async function fetchJournal() {
  if (!state.staticMode && shouldTryApi()) {
    try {
      const res = await fetch(apiUrl("/api/bets"));
      if (res.ok) {
        state.journal = await res.json();
        renderJournal();
        return;
      }
    } catch {
      state.staticMode = true;
    }
  }
  state.journal = loadStaticJournal();
  renderJournal();
}

async function fetchBacktest() {
  if (!state.staticMode && shouldTryApi()) {
    const res = await fetch(apiUrl("/api/backtest"));
    if (!res.ok) return;
    state.backtest = await res.json();
    renderBacktestProof();
    return;
  }
  const lkey = getLeagueKey();
  if (!state.staticBacktests[lkey]) state.staticBacktests[lkey] = await fetchJsonQuiet(`./data/backtest_${lkey}.json`);
  state.backtest = state.staticBacktests[lkey];
  renderBacktestProof();
}

/* ============================================================================
   RENDER: 1. STRATEGY & RISK GUIDE
============================================================================ */
function renderPresetCards() {
  const grid = $("presetCardsGrid");
  const entries = Object.entries(state.presets);
  if (!entries.length) return;

  grid.innerHTML = entries.map(([key, cfg]) => {
    const st = state.presetStats[key] || {};
    const active = state.activePreset === key ? "active" : "";
    const wr = st.wr_pct != null ? `${st.wr_pct}%` : "—";
    const roi = st.roi_pct != null ? fmtSignedPct(st.roi_pct) : "—";
    const roiCls = st.roi_pct != null && st.roi_pct < 0 ? "text-red" : "text-accent";
    const dd = st.max_dd_pct != null ? `-${st.max_dd_pct}%` : "—";
    const endB = st.end_bankroll != null ? `$${Number(st.end_bankroll).toFixed(0)}` : "—";
    return `
      <button type="button" class="preset-card ${active}" data-preset="${key}">
        <div class="pc-top">
          <span class="pc-name">${cfg.label}</span>
          <span class="pc-tag">${cfg.tag || cfg.risk_level}</span>
        </div>
        <p class="pc-summary">${cfg.summary}</p>
        <div class="pc-stats">
          <div class="pc-stat"><span>Win Rate</span><strong>${wr}</strong></div>
          <div class="pc-stat"><span>Hist. ROI</span><strong class="${roiCls}">${roi}</strong></div>
          <div class="pc-stat"><span>Max Dip</span><strong>${dd}</strong></div>
          <div class="pc-stat"><span>$50 -> 1Yr</span><strong>${endB}</strong></div>
        </div>
        <div class="pc-bestfor"><strong>Risk:</strong> ${cfg.risk_level} &middot; <strong>Style:</strong> ${cfg.return_style} &mdash; ${cfg.best_for}</div>
      </button>
    `;
  }).join("");

  grid.querySelectorAll(".preset-card").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.dataset.preset;
      const p = state.presets[key];
      if (!p) return;
      state.activePreset = key;
      state.kelly = p.kelly_frac;
      state.maxPct = p.max_pct;
      state.minAsk = p.min_ask;
      state.minEdge = p.min_edge;
      state.maxEdge = p.max_edge;
      $("kellyInput").value = p.kelly_frac.toFixed(2);
      $("maxPctInput").value = (p.max_pct * 100).toFixed(1);
      $("minAskInput").value = Math.round(p.min_ask * 100);
      $("minEdgeInput").value = (p.min_edge * 100).toFixed(1);
      $("maxEdgeInput").value = (p.max_edge * 100).toFixed(1);
      renderPresetCards();
      fetchScanAndMonteCarlo();
    });
  });
}

/* ============================================================================
   RENDER: 2. TRADE EXECUTION DESK + DETACHABLE TRADE WINDOWS
============================================================================ */
function renderAltLegsHtml(alts, prefixKey, idx) {
  if (!alts || !alts.length) return "";
  const backupCount = alts.filter((a) => String(a.signal || "").startsWith("PLAY")).length;
  const hint = backupCount > 0 ? `${backupCount} backup` : "near-miss";
  return `
    <details class="alt-legs-box">
      <summary class="alt-legs-summary">
        <span>Other Qualifying Odds (${alts.length})</span>
        <span class="mono muted-sm">${hint}</span>
      </summary>
      <div class="alt-legs-list">
        ${alts.map((a, aIdx) => {
          const tagCls = String(a.signal || "").startsWith("PLAY")
            ? "badge-green"
            : (a.signal === "CAP_PASS" ? "badge-amber" : "badge-muted");
          return `
            <div class="alt-leg-row" title="${a.reason_desc || ""}">
              <div class="alt-leg-info">
                <div class="alt-leg-ui">${a.kalshi_ui}</div>
                <div class="alt-leg-sub">${a.series.replace("KX", "")} &middot; Model ${pct(a.p_model)} &middot; Book ${pct(a.espn_book)} &middot; <strong class="${a.net_edge >= 0.04 ? "text-accent" : ""}">${fmtSignedPct(a.net_edge * 100)}</strong></div>
              </div>
              <div class="alt-leg-right">
                <span class="badge ${tagCls}">${a.reason_tag}</span>
                <button class="btn btn-secondary btn-xs alt-log-btn" data-prefix="${prefixKey}" data-pick-idx="${idx}" data-alt-idx="${aIdx}" type="button" title="${a.reason_desc || "Log this alternative leg"}">Log</button>
              </div>
            </div>
          `;
        }).join("")}
      </div>
    </details>
  `;
}

function renderScanViews() {
  const d = state.scanData;
  if (!d) return;
  $("lastUpdatedBadge").textContent = d.updated_utc
    ? `Live: ${d.updated_utc.slice(0, 16).replace("T", " ")} UTC`
    : "Live";

  const picks = d.picks || [];
  $("picksCountBadge").textContent = picks.length;
  const totalRisk = picks.reduce((s, r) => s + Number(r.stake_usd || 0), 0);
  const avgEdge = picks.length ? picks.reduce((s, r) => s + Number(r.net_edge || 0), 0) / picks.length : 0;

  $("kpiRisk").textContent = `$${totalRisk.toFixed(2)}`;
  $("kpiAvgEdge").textContent = picks.length ? `+${(avgEdge * 100).toFixed(1)}%` : "—";

  const grid = $("picksGrid");
  if (!picks.length) {
    grid.innerHTML = `<div class="subpanel"><p class="muted-sm">No upcoming EPL picks match your current filters (Net Edge ${(state.minEdge * 100).toFixed(0)}%–${(state.maxEdge * 100).toFixed(0)}%, Ask &ge; ${(state.minAsk * 100).toFixed(0)}&cent;). Try switching to <strong>Balanced Growth</strong> or turning off <code>SHARP_OK</code>.</p></div>`;
    return;
  }

  grid.innerHTML = picks.map((p, idx) => {
    const searchQ = encodeURIComponent(p.fixture.replace(" vs ", " "));
    const kalshiUrl = `https://kalshi.com/markets?search=${searchQ}`;
    const askCents = Math.round(Number(p.kalshi_ask) * 100);
    return `
      <article class="trade-tile">
        <div class="trade-tile-head">
          <div>
            <div class="tile-meta"><strong>${p.league || "EPL"}</strong> &bull; ${p.kickoff_et} &bull; ${p.series} &bull; ${p.lineup}</div>
            <div class="tile-fixture">${p.fixture}</div>
          </div>
          ${signalBadge(p.signal)}
        </div>

        <div class="click-guide">
          <div class="click-guide-label">Exact Click on Kalshi</div>
          <div class="click-guide-text">${p.kalshi_ui}</div>
        </div>

        <div class="tile-metrics">
          <div class="tile-metric"><span class="tm-lbl">Model Win%</span><span class="tm-val">${pct(p.p_model)}</span></div>
          <div class="tile-metric"><span class="tm-lbl">DraftKings</span><span class="tm-val">${pct(p.espn_book)}</span></div>
          <div class="tile-metric"><span class="tm-lbl">Net Edge</span><span class="tm-val text-accent">+${(p.net_edge * 100).toFixed(1)}%</span></div>
          <div class="tile-metric"><span class="tm-lbl">Max Ask</span><span class="tm-val">${askCents}&cent;</span></div>
        </div>

        <div class="tile-notes">
          <span>${p.inj_notes || "No major injuries flagged"}</span>
          <code>${p.ticker}</code>
        </div>

        ${renderAltLegsHtml(p.alternatives, "card", idx)}

        <div class="tile-footer">
          <div class="stake-readout">
            Bet <strong>$${Number(p.stake_usd).toFixed(2)}</strong> (${p.contracts} sh)
          </div>
          <div class="tile-actions">
            <button class="btn btn-ghost btn-xs pop-out-btn" data-idx="${idx}" type="button" title="Open in separate draggable trade window">Pop Out</button>
            <a class="btn btn-secondary btn-xs" href="${kalshiUrl}" target="_blank" rel="noopener">Kalshi &#8599;</a>
            <button class="btn btn-primary btn-xs log-bet-btn" data-idx="${idx}" type="button">Log Trade</button>
          </div>
        </div>
      </article>
    `;
  }).join("");

  grid.querySelectorAll(".pop-out-btn").forEach((b) => {
    b.addEventListener("click", () => openFloatingTradeWindow(picks[Number(b.dataset.idx)]));
  });
  grid.querySelectorAll(".log-bet-btn").forEach((b) => {
    b.addEventListener("click", () => logBet(picks[Number(b.dataset.idx)]));
  });
  grid.querySelectorAll(".alt-log-btn").forEach((b) => {
    b.addEventListener("click", () => {
      const pk = picks[Number(b.dataset.pickIdx)];
      const alt = pk?.alternatives?.[Number(b.dataset.altIdx)];
      if (alt) logBet(alt);
    });
  });
}

function openFloatingTradeWindow(pick, offsetIndex = null) {
  if (!pick) return;
  const existing = state.floatingTrades.get(pick.ticker);
  if (existing) {
    existing.pick = pick;
    existing.z = ++state.topZ;
    renderFloatingWindows();
    return;
  }
  const n = offsetIndex != null ? offsetIndex : state.floatingTrades.size;
  const x = Math.max(20, Math.min(window.innerWidth - 370, 48 + (n % 4) * 355));
  const y = Math.max(76, Math.min(window.innerHeight - 310, 92 + Math.floor(n / 4) * 280));
  state.floatingTrades.set(pick.ticker, {
    pick,
    x,
    y,
    z: ++state.topZ,
    customStake: Number(pick.stake_usd || 2.0),
  });
  renderFloatingWindows();
}

function refreshOpenFloatingWindows() {
  if (!state.floatingTrades.size || !state.scanData?.picks) return;
  const byTicker = new Map(state.scanData.picks.map((p) => [p.ticker, p]));
  for (const [ticker, winState] of state.floatingTrades.entries()) {
    if (byTicker.has(ticker)) {
      winState.pick = byTicker.get(ticker);
      winState.customStake = Number(winState.pick.stake_usd || winState.customStake);
    }
  }
  renderFloatingWindows();
}

function renderFloatingWindows() {
  const layer = $("floatingLayer");
  layer.innerHTML = "";

  for (const [ticker, ws] of state.floatingTrades.entries()) {
    const p = ws.pick;
    const costPerSh = Number(p.kalshi_ask) + Number(p.fee || 0.02);
    const estShares = Math.max(1, Math.floor(ws.customStake / Math.max(0.05, costPerSh)));
    const actualRisk = estShares * costPerSh;
    const winProfit = estShares - actualRisk;
    const searchQ = encodeURIComponent(p.fixture.replace(" vs ", " "));
    const kalshiUrl = `https://kalshi.com/markets?search=${searchQ}`;

    const el = document.createElement("div");
    el.className = "float-trade-win";
    el.style.left = `${ws.x}px`;
    el.style.top = `${ws.y}px`;
    el.style.zIndex = String(ws.z);

    el.innerHTML = `
      <div class="ftw-bar">
        <span class="ftw-title">${p.fixture} &middot; ${p.series}</span>
        <button class="ftw-close" type="button" title="Close trade window">&times;</button>
      </div>
      <div class="ftw-body">
        <div class="tile-meta">${p.kickoff_et} &bull; ${p.lineup}</div>
        <div class="click-guide">
          <div class="click-guide-label">Exact Click on Kalshi</div>
          <div class="click-guide-text">${p.kalshi_ui}</div>
        </div>
        <div class="tile-metrics">
          <div class="tile-metric"><span class="tm-lbl">Model</span><span class="tm-val">${pct(p.p_model)}</span></div>
          <div class="tile-metric"><span class="tm-lbl">Book</span><span class="tm-val">${pct(p.espn_book)}</span></div>
          <div class="tile-metric"><span class="tm-lbl">Edge</span><span class="tm-val text-accent">+${(p.net_edge * 100).toFixed(1)}%</span></div>
          <div class="tile-metric"><span class="tm-lbl">Ask</span><span class="tm-val">${Math.round(p.kalshi_ask * 100)}&cent;</span></div>
        </div>
        <div class="ftw-calc">
          <div>
            <span>Test Stake $</span>
            <input type="number" step="0.50" min="0.50" value="${ws.customStake.toFixed(2)}" class="ftw-stake-in" />
          </div>
          <div class="mono ftw-pay-out">
            ${estShares} sh &rarr; Win <strong class="text-accent">+$${winProfit.toFixed(2)}</strong>
          </div>
        </div>
        ${renderAltLegsHtml(p.alternatives, ticker, 0)}
        <div class="tile-actions">
          <a class="btn btn-secondary btn-xs" href="${kalshiUrl}" target="_blank" rel="noopener">Open Kalshi &#8599;</a>
          <button class="btn btn-primary btn-xs ftw-log-btn" type="button">Log $${actualRisk.toFixed(2)}</button>
        </div>
      </div>
    `;

    el.addEventListener("mousedown", () => {
      ws.z = ++state.topZ;
      el.style.zIndex = String(ws.z);
    });

    const bar = el.querySelector(".ftw-bar");
    bar.addEventListener("mousedown", (e) => {
      if (e.target.closest("button")) return;
      e.preventDefault();
      const startX = e.clientX - ws.x;
      const startY = e.clientY - ws.y;
      const onMove = (ev) => {
        ws.x = Math.max(8, Math.min(window.innerWidth - 180, ev.clientX - startX));
        ws.y = Math.max(8, Math.min(window.innerHeight - 80, ev.clientY - startY));
        el.style.left = `${ws.x}px`;
        el.style.top = `${ws.y}px`;
      };
      const onUp = () => {
        window.removeEventListener("mousemove", onMove);
        window.removeEventListener("mouseup", onUp);
      };
      window.addEventListener("mousemove", onMove);
      window.addEventListener("mouseup", onUp);
    });

    el.querySelector(".ftw-close").addEventListener("click", () => {
      state.floatingTrades.delete(ticker);
      renderFloatingWindows();
    });

    const stakeInput = el.querySelector(".ftw-stake-in");
    stakeInput.addEventListener("input", () => {
      ws.customStake = Math.max(0.5, Number(stakeInput.value) || 0.5);
      const nSh = Math.max(1, Math.floor(ws.customStake / Math.max(0.05, costPerSh)));
      const rsk = nSh * costPerSh;
      const prof = nSh - rsk;
      el.querySelector(".ftw-pay-out").innerHTML = `${nSh} sh &rarr; Win <strong class="text-accent">+$${prof.toFixed(2)}</strong>`;
      el.querySelector(".ftw-log-btn").textContent = `Log $${rsk.toFixed(2)}`;
    });

    el.querySelector(".ftw-log-btn").addEventListener("click", () => {
      const nSh = Math.max(1, Math.floor(ws.customStake / Math.max(0.05, costPerSh)));
      logBet({ ...p, contracts: nSh, stake_usd: Number((nSh * costPerSh).toFixed(2)) });
    });

    el.querySelectorAll(".alt-log-btn").forEach((b) => {
      b.addEventListener("click", () => {
        const alt = p?.alternatives?.[Number(b.dataset.altIdx)];
        if (alt) logBet(alt);
      });
    });

    layer.appendChild(el);
  }
}

/* ============================================================================
   RENDER: 3. MONTE CARLO SIMULATOR & PLAIN-ENGLISH PROOF
============================================================================ */
function renderMonteCarlo() {
  const m = state.mcData;
  const slate = m?.slate || state.scanData?.slate_mc;
  if (slate) {
    $("slateCountText").textContent = slate.n_picks;
    $("slateRiskTag").textContent = `$${Number(slate.total_risked).toFixed(2)} risked across ${slate.n_picks} games`;

    $("slateKpiRow").innerHTML = `
      <div class="sk-box">
        <span>Expected Profit</span>
        <strong class="${slate.expected_profit_usd >= 0 ? "text-accent" : "text-red"}">${fmtSignedUsd(slate.expected_profit_usd)} (${fmtSignedPct(slate.expected_roi_on_risk_pct)})</strong>
      </div>
      <div class="sk-box">
        <span>Chance Slate Wins</span>
        <strong>${slate.prob_profit_pct}%</strong>
      </div>
      <div class="sk-box">
        <span>Median Balance</span>
        <strong>$${slate.p50_bankroll.toFixed(2)} (${fmtSignedPct(slate.p50_ret_pct)})</strong>
      </div>
      <div class="sk-box">
        <span>10th – 90th Range</span>
        <strong>$${slate.p10_bankroll.toFixed(0)} – $${slate.p90_bankroll.toFixed(0)}</strong>
      </div>
    `;

    const hist = slate.histogram || [];
    const maxPct = Math.max(1, ...hist.map((h) => h.pct));
    $("slateHistBars").innerHTML = hist.length
      ? hist.map((h) => `
          <div class="hbar-col" title="${h.label}: ${h.pct}% of simulations">
            <span class="hbar-pct">${h.pct.toFixed(0)}%</span>
            <div class="hbar-fill ${h.is_profit ? "profit" : ""}" style="height: ${Math.max(8, Math.round((h.pct / maxPct) * 62))}px"></div>
            <span class="hbar-lbl">${h.label}</span>
          </div>
        `).join("")
      : `<p class="muted-sm">No active picks to simulate right now.</p>`;
  }

  const lt = m?.long_term;
  if (lt && lt.horizons) {
    $("mcSampleTag").textContent = `Resampled from ${lt.sample_bets} past trades (${lt.sample_wr_pct}% WR)`;
    const order = ["gameweek", "week", "month", "year"];
    $("horizonCardsGrid").innerHTML = order.map((k) => {
      const h = lt.horizons[k];
      if (!h) return "";
      const extra = k === "year"
        ? `<span>Median Dip: -${h.median_max_dd_pct}%</span>`
        : `<span>Chance Up: ${h.prob_profit_pct}%</span>`;
      return `
        <div class="h-card">
          <div class="h-label">${h.label}</div>
          <div class="h-sub">${h.sublabel}</div>
          <div>
            <span class="h-median">$${h.p50_bankroll.toFixed(2)}</span>
            <span class="h-ret">${fmtSignedPct(h.p50_ret_pct)}</span>
          </div>
          <div class="h-band">
            <span>P10: $${h.p10_bankroll.toFixed(0)} (${fmtSignedPct(h.p10_ret_pct)})</span>
            <span>P90: $${h.p90_bankroll.toFixed(0)} (${fmtSignedPct(h.p90_ret_pct)})</span>
            ${extra}
          </div>
        </div>
      `;
    }).join("");

    if (lt.fan_curve?.length) {
      drawFanChart(lt.fan_curve);
    }
  }
}

function drawFanChart(curve) {
  const canvas = $("mcFanCanvas");
  if (!canvas || !curve.length) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  const cs = getComputedStyle(document.documentElement);
  const gridCol = cs.getPropertyValue("--chart-grid").trim() || "#e5e7eb";
  const axisCol = cs.getPropertyValue("--chart-axis").trim() || "#71717a";
  const accent = cs.getPropertyValue("--accent-ink").trim() || "#10a37f";
  const outerBand = cs.getPropertyValue("--grid-band-outer").trim() || "rgba(16,163,127,0.1)";
  const innerBand = cs.getPropertyValue("--grid-band-inner").trim() || "rgba(16,163,127,0.18)";

  const maxV = Math.max(...curve.map((c) => c.p90)) * 1.06;
  const minV = Math.max(0, Math.min(...curve.map((c) => c.p10)) * 0.9);
  const pad = { l: 54, r: 16, t: 16, b: 28 };
  const xAt = (i) => pad.l + (i / Math.max(1, curve.length - 1)) * (W - pad.l - pad.r);
  const yAt = (v) => H - pad.b - ((v - minV) / Math.max(1e-6, maxV - minV)) * (H - pad.t - pad.b);

  ctx.strokeStyle = gridCol;
  ctx.lineWidth = 1;
  ctx.font = "11px 'JetBrains Mono', monospace";
  for (let g = 0; g <= 4; g++) {
    const val = minV + (g / 4) * (maxV - minV);
    const y = yAt(val);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.fillStyle = axisCol;
    ctx.fillText(`$${val.toFixed(0)}`, 6, y + 4);
  }

  // X ticks
  [0, 10, 20, 30, 38].forEach((gw) => {
    const x = xAt(gw);
    ctx.fillStyle = axisCol;
    ctx.fillText(`GW${gw}`, x - 12, H - 8);
  });

  const fillBand = (hiKey, loKey, color) => {
    ctx.fillStyle = color;
    ctx.beginPath();
    curve.forEach((pt, i) => {
      const x = xAt(i), y = yAt(pt[hiKey]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    for (let i = curve.length - 1; i >= 0; i--) {
      ctx.lineTo(xAt(i), yAt(curve[i][loKey]));
    }
    ctx.closePath();
    ctx.fill();
  };

  fillBand("p90", "p10", outerBand);
  fillBand("p75", "p25", innerBand);

  // Starting bankroll dotted reference
  const startY = yAt(curve[0].p50);
  ctx.save();
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = axisCol;
  ctx.beginPath(); ctx.moveTo(pad.l, startY); ctx.lineTo(W - pad.r, startY); ctx.stroke();
  ctx.restore();

  // Median line
  ctx.strokeStyle = accent;
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  curve.forEach((pt, i) => {
    const x = xAt(i), y = yAt(pt.p50);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();

  const last = curve[curve.length - 1];
  ctx.fillStyle = accent;
  ctx.font = "600 12px 'JetBrains Mono', monospace";
  ctx.fillText(`Median $${last.p50.toFixed(0)}`, Math.max(pad.l, xAt(curve.length - 1) - 94), Math.max(14, yAt(last.p50) - 8));
}

function renderLeaguePills() {
  const bar = $("leaguePills");
  if (!bar) return;
  bar.innerHTML = state.allLeagues.map((lg) => {
    const active = state.selectedLeagues.includes(lg) ? "active" : "";
    return `<button type="button" class="league-pill ${active}" data-league="${lg}">${lg}</button>`;
  }).join("");

  bar.querySelectorAll(".league-pill").forEach((b) => {
    b.addEventListener("click", async () => {
      const lg = b.dataset.league;
      const has = state.selectedLeagues.includes(lg);
      if (has && state.selectedLeagues.length === 1) {
        showToast("Keep at least 1 league selected.");
        return;
      }
      state.selectedLeagues = has
        ? state.selectedLeagues.filter((x) => x !== lg)
        : [...state.selectedLeagues, lg];
      await Promise.all([loadConfig(), fetchScanAndMonteCarlo()]);
    });
  });
}

function renderBacktestProof() {
  const b = state.backtest;
  if (!b) return;
  const o = b.overall;
  const p = b.portfolio_5k;
  $("glossBrierVal").textContent = `${o.ens_brier} vs ${o.mkt_brier}`;
  $("glossRoiVal").textContent = `${p["roi%"] >= 0 ? "+" : ""}${p["roi%"]}% (${p["wr%"]}% WR)`;

  if ($("backtestLeaguesTbody") && b.by_league) {
    $("backtestLeaguesTbody").innerHTML = b.by_league.map((r) => `
      <tr>
        <td><strong>${r.league}</strong></td>
        <td>${r.quotes}</td>
        <td class="${r.brier <= r.mkt_brier ? "text-accent" : ""}">${r.brier.toFixed(4)}</td>
        <td>${r.mkt_brier.toFixed(4)}</td>
        <td>${r.bets}</td>
        <td>${r.wr_pct}%</td>
        <td class="${r.roi_pct >= 0 ? "text-accent" : "text-red"}">${r.roi_pct >= 0 ? "+" : ""}${r.roi_pct}%</td>
      </tr>
    `).join("");
  }

  $("backtestLinesTbody").innerHTML = b.by_line.map((r) => `
    <tr>
      <td>O/U ${r.line}</td>
      <td>${r.quotes}</td>
      <td class="${r.brier <= r.mkt_brier ? "text-accent" : ""}">${r.brier.toFixed(4)}</td>
      <td>${r.mkt_brier.toFixed(4)}</td>
      <td>${r.bets}</td>
      <td>${r.wr_pct}%</td>
      <td class="${r.roi_pct >= 0 ? "text-accent" : "text-red"}">${r.roi_pct >= 0 ? "+" : ""}${r.roi_pct}%</td>
    </tr>
  `).join("");
}

/* ============================================================================
   RENDER: 4. BET JOURNAL
============================================================================ */
async function logBet(pick) {
  const payload = {
    ticker: pick.ticker,
    series: pick.series,
    fixture: pick.fixture,
    kalshi_ui: pick.kalshi_ui,
    side: pick.side,
    kickoff_et: pick.kickoff_et,
    p_model: pick.p_model,
    espn_book: pick.espn_book,
    kalshi_ask: pick.kalshi_ask,
    fee: pick.fee,
    contracts: Math.max(1, pick.contracts),
    stake_usd: pick.stake_usd > 0 ? pick.stake_usd : (pick.kalshi_ask + pick.fee),
    preset_mode: state.activePreset,
  };
  if (state.staticMode || !shouldTryApi()) {
    const cur = loadStaticJournal().bets;
    cur.unshift({
      ...payload,
      id: Date.now(),
      created_at: new Date().toISOString(),
      status: "OPEN",
      pnl_usd: 0,
    });
    saveStaticJournalBets(cur);
    showToast(`Saved trade locally: ${pick.fixture}`);
    await fetchJournal();
    return;
  }
  const res = await fetch(apiUrl("/api/bets"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (res.ok) {
    showToast(`Logged trade: ${pick.fixture}`);
    await fetchJournal();
  }
}

function renderJournal() {
  const j = state.journal;
  if (!j) return;
  const s = j.summary;
  $("journalCountBadge").textContent = s.total_logged;
  const pnlEl = $("kpiJournalPnl");
  pnlEl.textContent = fmtSignedUsd(s.realized_pnl_usd);
  pnlEl.className = s.realized_pnl_usd > 0 ? "text-accent" : s.realized_pnl_usd < 0 ? "text-red" : "";

  $("journalSummaryLine").textContent =
    `Open: ${s.open_count} ($${s.open_exposure_usd.toFixed(2)}) · Settled: ${s.settled_count} (${s.wins}W–${s.losses}L, ${s.win_rate_pct}% WR) · Realized ROI: ${s.realized_roi_pct}%`;

  if (!j.bets.length) {
    $("journalTbody").innerHTML = `<tr><td colspan="9" class="muted-sm">No bets logged yet. Click "Log Trade" on any ticket above to record it here.</td></tr>`;
    return;
  }

  $("journalTbody").innerHTML = j.bets.map((b) => {
    const badgeCls = b.status === "WON" ? "badge-green" : b.status === "LOST" ? "badge-red" : "badge-muted";
    const pnlStr = b.status === "OPEN" ? "—" : fmtSignedUsd(b.pnl_usd);
    return `
      <tr>
        <td class="mono">${b.created_at.slice(0, 16)}</td>
        <td class="mono">${b.kickoff_et}</td>
        <td><strong>${b.fixture}</strong></td>
        <td class="mono">${b.kalshi_ui}</td>
        <td class="mono">${b.contracts} @ ${Math.round(b.kalshi_ask * 100)}&cent;</td>
        <td class="mono">$${Number(b.stake_usd).toFixed(2)}</td>
        <td><span class="badge ${badgeCls}">${b.status}</span></td>
        <td class="mono ${b.pnl_usd > 0 ? "text-accent" : b.pnl_usd < 0 ? "text-red" : ""}">${pnlStr}</td>
        <td>
          <button class="btn btn-secondary btn-xs" onclick="manualSettle(${b.id}, 'WON')">W</button>
          <button class="btn btn-secondary btn-xs" onclick="manualSettle(${b.id}, 'LOST')">L</button>
          <button class="btn btn-danger-ghost btn-xs" onclick="delBet(${b.id})">&times;</button>
        </td>
      </tr>
    `;
  }).join("");
}

window.manualSettle = async (id, status) => {
  if (state.staticMode || !shouldTryApi()) {
    const cur = loadStaticJournal().bets.map((b) => {
      if (b.id !== id) return b;
      const cost = Number(b.kalshi_ask) + Number(b.fee || 0.02);
      const pnl = status === "WON" ? Number(b.contracts) * (1 - cost) : -Number(b.stake_usd);
      return { ...b, status, pnl_usd: Math.round(pnl * 100) / 100 };
    });
    saveStaticJournalBets(cur);
    await fetchJournal();
    return;
  }
  await fetch(apiUrl(`/api/bets/${id}`), {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ status }),
  });
  await fetchJournal();
};

window.delBet = async (id) => {
  if (state.staticMode || !shouldTryApi()) {
    saveStaticJournalBets(loadStaticJournal().bets.filter((b) => b.id !== id));
    await fetchJournal();
    return;
  }
  await fetch(apiUrl(`/api/bets/${id}`), { method: "DELETE" });
  await fetchJournal();
};

/* ============================================================================
   EVENT BINDINGS & BOOT
============================================================================ */
function bindControls() {
  $("bankrollInput").addEventListener("change", () => {
    state.bankroll = Math.max(5, Number($("bankrollInput").value) || 50);
    fetchScanAndMonteCarlo();
  });

  $("sharpOnlyToggle").addEventListener("change", () => {
    state.sharpOnly = $("sharpOnlyToggle").checked;
    fetchScanAndMonteCarlo();
  });

  $("tuneToggleBtn").addEventListener("click", () => {
    $("tuneDrawer").classList.toggle("hidden");
  });

  $("applyCustomBtn").addEventListener("click", () => {
    state.activePreset = "custom";
    state.kelly = Number($("kellyInput").value) || 0.5;
    state.maxPct = (Number($("maxPctInput").value) || 8) / 100;
    state.minAsk = (Number($("minAskInput").value) || 48) / 100;
    state.minEdge = (Number($("minEdgeInput").value) || 4) / 100;
    state.maxEdge = (Number($("maxEdgeInput").value) || 11) / 100;
    renderPresetCards();
    fetchScanAndMonteCarlo();
  });

  $("themeToggleBtn").addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme") || "light";
    applyTheme(cur === "light" ? "dark" : "light");
  });

  $("popAllTradesBtn").addEventListener("click", () => {
    const picks = state.scanData?.picks || [];
    if (!picks.length) {
      showToast("No active picks to tile.");
      return;
    }
    picks.slice(0, 6).forEach((p, idx) => openFloatingTradeWindow(p, idx));
    showToast(`Opened ${Math.min(6, picks.length)} floating trade windows.`);
  });

  $("refreshBtn").addEventListener("click", async () => {
    const b = $("refreshBtn");
    b.disabled = true;
    b.textContent = "Refreshing...";
    try {
      if (!state.staticMode && shouldTryApi()) {
        await fetch(apiUrl("/api/refresh"), { method: "POST" });
        await fetchScanAndMonteCarlo();
        showToast("Live Kalshi, DraftKings & FPL data refreshed.");
      } else {
        state.staticRaw = null;
        await fetchScanAndMonteCarlo();
        showToast("Reloaded latest auto-synced GitHub Actions snapshot (updates every 30m).");
      }
    } finally {
      b.disabled = false;
      b.textContent = "Refresh Live Odds";
    }
  });

  $("autoSettleBtn").addEventListener("click", async () => {
    if (state.staticMode || !shouldTryApi()) {
      showToast("In GitHub Pages mode, mark W / L manually or connect ?api= backend.");
      return;
    }
    const res = await fetch(apiUrl("/api/bets/settle"), { method: "POST" });
    const d = await res.json();
    state.journal = { bets: d.bets, summary: d.summary };
    renderJournal();
    showToast(`Checked ${d.checked} open bets, settled ${d.settled}.`);
  });

  $("eplOnlyLeaguesBtn")?.addEventListener("click", async () => {
    state.selectedLeagues = ["EPL"];
    await Promise.all([loadConfig(), fetchScanAndMonteCarlo()]);
    showToast("Filtered to EPL only.");
  });

  $("verifiedOnlyLeaguesBtn")?.addEventListener("click", async () => {
    state.selectedLeagues = ["EPL", "La Liga"];
    await Promise.all([loadConfig(), fetchScanAndMonteCarlo()]);
    showToast("Showing EPL + La Liga (+ROI leagues).");
  });
}

(async function init() {
  if (!IS_LOCAL_HOST) {
    $("homeSiteLink")?.classList.remove("hidden");
  }
  const initBank = Number($("bankrollInput")?.value);
  if (Number.isFinite(initBank) && initBank >= 5) {
    state.bankroll = initBank;
  }
  applyTheme(localStorage.getItem(THEME_KEY) || "light");
  loadWorkspaceLayout();
  initWorkspaceDragAndDrop();
  bindControls();
  await loadConfig();
  await Promise.all([fetchScanAndMonteCarlo(), fetchJournal()]);
})();
