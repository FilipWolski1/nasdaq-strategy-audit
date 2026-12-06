import os
import sys
import csv
import glob
import json
import sqlite3
import webbrowser
from datetime import datetime, timedelta


def parse_timestamp_to_utc4_ms(dt_str: str, offset_hours: float = 0.0) -> int:
    """
    Szybki parser daty z CSV / SQLite zwracający timestamp w milisekundach (w docelowej strefie UTC-4).
    """
    s = dt_str.strip().replace(".", "-").replace("/", "-").replace("T", " ")
    if len(s) == 10:
        s += " 00:00:00"
    elif len(s) == 16:
        s += ":00"
    elif len(s) > 19:
        s = s[:19]

    dt = datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
    if offset_hours != 0:
        dt = dt + timedelta(hours=offset_hours)
    epoch = datetime(1970, 1, 1)
    return int((dt - epoch).total_seconds() * 1000)


def load_initial_candles(max_days_to_embed: int = 90):
    """
    Wczytuje świece 1M z pliku CSV w obecnym folderze (lub z bazy nasdaq_data.db, jeśli brak CSV).
    """
    cwd = os.getcwd()
    csv_files = [
        f for f in glob.glob(os.path.join(cwd, "*.csv"))
        if not os.path.basename(f).startswith("powell_")
    ]

    rows = []
    source_name = "Demo NASDAQ 1M (Wczytaj własny plik CSV przyciskiem u góry)"

    # 1. Próba wczytania z pliku CSV w folderze
    if csv_files:
        csv_path = max(csv_files, key=os.path.getmtime)
        source_name = os.path.basename(csv_path)
        print(f"[1/3] Wczytywanie pliku CSV z folderu: {source_name} ...")
        try:
            with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
                sample = f.read(4096)
                f.seek(0)
                dialect_delim = "\t" if "\t" in sample else (";" if ";" in sample else ",")
                reader = csv.reader(f, delimiter=dialect_delim)
                for parts in reader:
                    if not parts or len(parts) < 5:
                        continue
                    p0 = parts[0].strip()
                    if not p0 or not p0[0].isdigit():
                        continue
                    try:
                        if ":" in parts[1] and len(parts) >= 6:
                            dt_raw = f"{p0} {parts[1].strip()}"
                            o, h, l, c = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
                        else:
                            dt_raw = p0
                            o, h, l, c = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                        ts_ms = parse_timestamp_to_utc4_ms(dt_raw, 0.0)
                        rows.append([ts_ms, round(o, 2), round(h, 2), round(l, 2), round(c, 2)])
                    except Exception:
                        continue
        except Exception as e:
            print(f"[OSTRZEŻENIE]: Błąd odczytu CSV ({e}).")

    # 2. Fallback: baza nasdaq_data.db (jeśli istnieje w folderze)
    db_path = os.path.join(cwd, "nasdaq_data.db")
    if not rows and os.path.exists(db_path):
        print("[1/3] Brak pliku CSV – wczytywanie świec 1M z bazy SQLite 'nasdaq_data.db'...")
        try:
            with sqlite3.connect(db_path) as conn:
                cur = conn.cursor()
                cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
                tables = [r[0] for r in cur.fetchall()]
                if "session_candles_ny" in tables:
                    source_name = "nasdaq_data.db (session_candles_ny)"
                    cur.execute("SELECT NY_Time_Str, Open, High, Low, Close FROM session_candles_ny ORDER BY NY_Time_Str")
                    for dt_s, o, h, l, c in cur.fetchall():
                        try:
                            ts_ms = parse_timestamp_to_utc4_ms(str(dt_s), 0.0)
                            rows.append([ts_ms, round(float(o), 2), round(float(h), 2), round(float(l), 2), round(float(c), 2)])
                        except Exception:
                            continue
                elif "intraday_1m" in tables:
                    source_name = "nasdaq_data.db (intraday_1m -> UTC-4)"
                    cur.execute("SELECT * FROM intraday_1m")
                    col_names = [desc[0] for desc in cur.description]
                    dt_idx = col_names.index("Datetime_NY") if "Datetime_NY" in col_names else 0
                    o_idx = col_names.index("Open")
                    h_idx = col_names.index("High")
                    l_idx = col_names.index("Low")
                    c_idx = col_names.index("Close")
                    offset_h = 0.0 if "Datetime_NY" in col_names else -7.0
                    for r in cur.fetchall():
                        try:
                            ts_ms = parse_timestamp_to_utc4_ms(str(r[dt_idx]), offset_h)
                            rows.append([
                                ts_ms,
                                round(float(r[o_idx]), 2),
                                round(float(r[h_idx]), 2),
                                round(float(r[l_idx]), 2),
                                round(float(r[c_idx]), 2),
                            ])
                        except Exception:
                            continue
        except Exception as e:
            print(f"[OSTRZEŻENIE]: Nie udało się wczytać nasdaq_data.db ({e}).")

    rows.sort(key=lambda x: x[0])

    if rows:
        cutoff_ms = rows[-1][0] - (max_days_to_embed * 86400 * 1000)
        rows = [r for r in rows if r[0] >= cutoff_ms]
        print(f"[2/3] Przygotowano {len(rows):,} świec 1M ze źródła: {source_name}")
    else:
        print("[1/3] Nie znaleziono pliku CSV w folderze – generuję dane startowe Demo (możesz wczytać CSV przyciskiem na stronie).")

    return rows, source_name


def build_asia_london_inspector():
    rows, source_name = load_initial_candles(max_days_to_embed=90)

    html_template = r"""<!DOCTYPE html>
<html lang="pl">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>NASDAQ Asia, London & NY Session Inspector (UTC-4)</title>
<script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/jspdf/2.5.1/jspdf.umd.min.js"></script>
<style>
  :root {
    --bg-deep: #080b12;
    --glass-bar: rgba(18, 24, 38, 0.88);
    --glass-card: linear-gradient(155deg, rgba(20, 26, 40, 0.94), rgba(12, 16, 26, 0.97));
    --glass-border: rgba(255, 255, 255, 0.11);
    --text-primary: #f1f5f9;
    --text-secondary: #94a3b8;
    --accent-cyan: #38bdf8;
    --asia-purple: #a855f7;
    --london-amber: #f59e0b;
    --ny-blue: #3b82f6;
    --bull-green: #089981;
    --bear-red: #f23645;
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }

  /* SZTYWNY UKŁAD GRID ZAPOBIEGAJĄCY ZAPADANIU SIĘ OSI X */
  html, body {
    width: 100vw;
    height: 100vh;
    overflow: hidden;
    background-color: var(--bg-deep);
    background-image:
      radial-gradient(circle at 15% 10%, rgba(168, 85, 247, 0.08) 0%, transparent 35%),
      radial-gradient(circle at 85% 10%, rgba(245, 158, 11, 0.08) 0%, transparent 35%);
    color: var(--text-primary);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    user-select: none;
  }

  .app-shell {
    display: grid;
    grid-template-rows: auto minmax(0, 1fr);
    width: 100vw;
    height: 100vh;
    padding: 8px 10px 10px 10px;
    gap: 8px;
  }

  .top-bar {
    background: var(--glass-bar);
    border: 1px solid var(--glass-border);
    border-radius: 11px;
    padding: 6px 12px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
    z-index: 30;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.55);
  }

  .bar-group {
    display: flex;
    align-items: center;
    gap: 5px;
  }

  .divider {
    width: 1px;
    height: 22px;
    background: rgba(255, 255, 255, 0.12);
    margin: 0 3px;
  }

  .btn-glass {
    background: rgba(255, 255, 255, 0.06);
    color: var(--text-primary);
    border: 1px solid rgba(255, 255, 255, 0.12);
    padding: 5px 10px;
    border-radius: 7px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 5px;
    white-space: nowrap;
  }

  .btn-glass:hover {
    background: rgba(255, 255, 255, 0.12);
    border-color: rgba(255, 255, 255, 0.25);
  }

  .btn-glass.primary {
    background: rgba(56, 189, 248, 0.2);
    border-color: rgba(56, 189, 248, 0.5);
    color: #e0f2fe;
  }

  .btn-glass.active-tool {
    background: rgba(56, 189, 248, 0.3);
    border-color: #38bdf8;
    color: #ffffff;
  }

  .btn-glass.danger:hover {
    background: rgba(242, 54, 69, 0.25);
    border-color: #f23645;
  }

  select.glass-select {
    background: #111623;
    color: var(--text-primary);
    border: 1px solid rgba(255, 255, 255, 0.15);
    padding: 4px 8px;
    border-radius: 7px;
    font-size: 12px;
    font-weight: 600;
    outline: none;
    cursor: pointer;
  }

  select.role-select { font-weight: 800; }
  select.role-ASIA   { border-color: rgba(168, 85, 247, 0.65); color: #e9d5ff; background: rgba(168, 85, 247, 0.18); }
  select.role-LONDON { border-color: rgba(245, 158, 11, 0.65); color: #fde68a; background: rgba(245, 158, 11, 0.18); }
  select.role-NY     { border-color: rgba(59, 130, 246, 0.70); color: #bfdbfe; background: rgba(59, 130, 246, 0.18); }
  select.role-select option { background: #111623; color: #f1f5f9; }

  .status-pill {
    font-size: 11px;
    color: var(--text-secondary);
    padding: 4px 8px;
    border-radius: 6px;
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.08);
    max-width: 240px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }

  /* GŁÓWNY OBSZAR WYKRESÓW (1 / 2 / 3 KOLUMNY) */
  .workspace {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    width: 100%;
    height: 100%;
    min-height: 0;
    min-width: 0;
  }

  .chart-card {
    background: var(--glass-card);
    border: 1px solid var(--glass-border);
    border-radius: 12px;
    display: grid;
    grid-template-rows: auto auto minmax(0, 1fr);
    height: 100%;
    min-height: 0;
    min-width: 0;
    overflow: hidden;
    position: relative;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.6);
  }

  .chart-card.hidden { display: none; }

  .chart-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 7px 12px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    background: rgba(10, 14, 22, 0.65);
    gap: 6px;
    flex-wrap: wrap;
  }

  .session-title {
    display: flex;
    align-items: center;
    gap: 7px;
    font-size: 12.5px;
    font-weight: 700;
    flex-wrap: wrap;
  }

  .session-stats-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 4px 12px;
    background: rgba(7, 10, 16, 0.8);
    border-bottom: 1px solid rgba(255, 255, 255, 0.06);
    font-size: 11px;
    font-family: Consolas, monospace;
    color: var(--text-secondary);
    gap: 8px;
    flex-wrap: wrap;
  }

  .seg-seq-chip {
    display: inline-block;
    padding: 1px 5px;
    border-radius: 4px;
    font-size: 10px;
    font-weight: 700;
    margin: 0 1px;
    background: rgba(255, 255, 255, 0.07);
  }

  .tf-segmented {
    display: inline-flex;
    background: #090d15;
    padding: 2px;
    border-radius: 7px;
    border: 1px solid rgba(255, 255, 255, 0.09);
    gap: 2px;
  }

  .tf-btn {
    background: transparent;
    color: var(--text-secondary);
    border: none;
    padding: 3px 8px;
    border-radius: 5px;
    font-size: 11px;
    font-weight: 700;
    cursor: pointer;
  }

  .tf-btn:hover { color: #ffffff; }

  .tf-btn.active {
    background: rgba(56, 189, 248, 0.24);
    color: #38bdf8;
    border: 1px solid rgba(56, 189, 248, 0.45);
  }

  .chart-box {
    width: 100%;
    height: 100%;
    min-height: 0;
    position: relative;
  }

  .floating-hud {
    position: absolute;
    top: 76px;
    left: 16px;
    z-index: 20;
    pointer-events: none;
    padding: 5px 10px;
    border-radius: 7px;
    background: rgba(11, 15, 25, 0.92);
    border: 1px solid rgba(56, 189, 248, 0.45);
    font-size: 11.5px;
    font-family: Consolas, monospace;
    color: #e0f2fe;
    display: none;
  }

  .drop-overlay {
    position: fixed;
    inset: 12px;
    border: 2px dashed #38bdf8;
    border-radius: 16px;
    background: rgba(14, 116, 144, 0.28);
    z-index: 200;
    display: none;
    align-items: center;
    justify-content: center;
    font-size: 20px;
    font-weight: 700;
    color: #e0f2fe;
    pointer-events: none;
  }

  .yaxislayer-above, .nsdrag { cursor: ns-resize !important; }
  .xaxislayer-above, .ewdrag { cursor: ew-resize !important; }

  .color-dot {
    width: 18px;
    height: 18px;
    border-radius: 50%;
    border: 2px solid rgba(255,255,255,0.6);
    cursor: pointer;
    padding: 0;
    background: transparent;
  }

  .glass-input {
    background: #111623;
    color: var(--text-primary);
    border: 1px solid rgba(255, 255, 255, 0.15);
    padding: 4px 8px;
    border-radius: 7px;
    font-size: 12px;
    font-weight: 600;
    outline: none;
  }
  #calStatus { max-width: 460px; }

  .sens-panel {
    position: fixed; top: 58px; left: 50%; transform: translateX(-50%);
    width: 540px; max-width: 94vw; max-height: calc(100vh - 70px); overflow-y: auto;
    z-index: 150; display: none;
    background: rgba(14, 19, 32, 0.98); border: 1px solid rgba(255, 255, 255, 0.18);
    border-radius: 12px; padding: 14px 16px; box-shadow: 0 18px 50px rgba(0, 0, 0, 0.75);
  }
  .sens-panel.open { display: block; }
  .sens-title { font-size: 13px; font-weight: 800; display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }
  .sens-sec-hdr { font-size: 11.5px; font-weight: 800; color: #38bdf8; text-transform: uppercase; letter-spacing: 0.5px; margin: 12px 0 6px; padding-top: 8px; border-top: 1px solid rgba(255,255,255,0.1); }
  .sens-row { margin: 9px 0 11px; }
  .sens-head { display: flex; justify-content: space-between; font-size: 12px; font-weight: 700; margin-bottom: 3px; }
  .sens-val { color: #38bdf8; font-family: Consolas, monospace; }
  .sens-ends { display: flex; justify-content: space-between; font-size: 10px; color: #64748b; margin-top: 1px; }
  .sens-help { font-size: 11px; color: #94a3b8; line-height: 1.4; margin-top: 3px; }
  .sens-pts { color: #cbd5e1; font-family: Consolas, monospace; }
  .sens-panel input[type=range] { width: 100%; accent-color: #38bdf8; cursor: pointer; }
  .sens-stats { width: 100%; border-collapse: collapse; font-size: 11.5px; font-family: Consolas, monospace; margin-top: 6px; }
  .sens-stats th, .sens-stats td { padding: 3px 6px; border-bottom: 1px solid rgba(255, 255, 255, 0.08); text-align: right; }
  .sens-stats th:first-child, .sens-stats td:first-child { text-align: left; }
  .sens-legend { font-size: 11px; margin: 8px 0; display: flex; gap: 12px; flex-wrap: wrap; }
</style>
</head>
<body>

<div id="dropOverlay" class="drop-overlay">
  Upuść plik CSV z danymi 1M tutaj...
</div>

<div id="sensPanel" class="sens-panel">
  <div class="sens-title">
    <span>⚙ Czułość klasyfikacji i detekcji konsolidacji</span>
    <button class="btn-glass" onclick="toggleSensPanel()">✕</button>
  </div>
  <div class="sens-help">
    <b>Typowy zakres sesji</b> = mediana (High−Low) ze wszystkich wczytanych dni:
    <span class="sens-pts" id="sensTyp">--</span>.
  </div>

  <div class="sens-sec-hdr">A. Klasyfikacja całej sesji (Open–Close)</div>

  <div class="sens-row">
    <div class="sens-head"><span>1. Maks. wyjście poza zakres Open–Close = KONSOLIDACJA</span><span class="sens-val" id="val_rangeMult"></span></div>
    <input type="range" id="rangeMult" min="0.15" max="1.20" step="0.05" value="0.40" oninput="onSensInput()" onchange="this.blur()">
    <div class="sens-ends"><span>← ciaśniejsza konsolidacja</span><span>szersza konsolidacja →</span></div>
    <div class="sens-help">Jeśli cena nie przekracza znacząco zakresu między otwarciem a zamknięciem sesji → <b>KONSOLIDACJA (biała)</b>. Gdy wybija poza Open–Close i wraca → <b>ZMIENNA</b> (dzielona na pod-ruchy). <span class="sens-pts" id="pts_rangeMult"></span></div>
  </div>

  <div class="sens-row">
    <div class="sens-head"><span>2. Jak duży ruch Open → Close = TREND</span><span class="sens-val" id="val_netMult"></span></div>
    <input type="range" id="netMult" min="0.2" max="1.2" step="0.05" value="0.5" oninput="onSensInput()" onchange="this.blur()">
    <div class="sens-ends"><span>← więcej trendów</span><span>więcej konsolidacji →</span></div>
    <div class="sens-help">Minimalny dystans |Close − Open|, aby cała sesja była uznana za jednolity <b>WZROST</b> lub <b>SPADEK</b>. <span class="sens-pts" id="pts_netMult"></span></div>
  </div>

  <div class="sens-row">
    <div class="sens-head"><span>3. Czystość trendu (udział Open–Close w High–Low)</span><span class="sens-val" id="val_trendThr"></span></div>
    <input type="range" id="trendThr" min="0.2" max="0.8" step="0.05" value="0.45" oninput="onSensInput()" onchange="this.blur()">
    <div class="sens-ends"><span>← łagodniej</span><span>tylko czyste trendy →</span></div>
    <div class="sens-help">Jaką część zakresu (High−Low) musi stanowić przedział |Close−Open|.</div>
  </div>

  <div class="sens-sec-hdr">B. Detekcja konsolidacji i impulsów wewnątrz sesji</div>

  <div class="sens-row">
    <div class="sens-head"><span>4. Maks. wysokość kanału konsolidacji (boxu)</span><span class="sens-val" id="val_consBoxMult"></span></div>
    <input type="range" id="consBoxMult" min="0.14" max="0.55" step="0.02" value="0.32" oninput="onSensInput()" onchange="this.blur()">
    <div class="sens-ends"><span>← tylko bardzo płaskie</span><span>szersze konsolidacje boczne →</span></div>
    <div class="sens-help">Maksymalna wysokość bocznego kanału (High−Low odcinka), w którym cena oscyluje góra–dół bez trwałego wybicia, aby odcinek został oznaczony jako <b>KONSOLIDACJA (biały box)</b>. <span class="sens-pts" id="pts_consBoxMult"></span></div>
  </div>

  <div class="sens-row">
    <div class="sens-head"><span>5. Min. czas trwania lokalnej konsolidacji</span><span class="sens-val" id="val_segConsMin"></span></div>
    <input type="range" id="segConsMin" min="10" max="90" step="5" value="25" oninput="onSensInput()" onchange="this.blur()">
    <div class="sens-ends"><span>← krótsze przystanki (10m)</span><span>tylko długie bazy (90m) →</span></div>
    <div class="sens-help">Minimalny czas (w minutach), przez jaki cena musi utrzymywać się w kanale bocznym, aby zaznaczyć <b>KONSOLIDACJĘ</b>.</div>
  </div>

  <div class="sens-row">
    <div class="sens-head"><span>6. Min. wielkość impulsu (Wzrost / Spadek)</span><span class="sens-val" id="val_segMoveMult"></span></div>
    <input type="range" id="segMoveMult" min="0.08" max="0.45" step="0.02" value="0.16" oninput="onSensInput()" onchange="this.blur()">
    <div class="sens-ends"><span>← drobniejsze fale</span><span>tylko główne ruchy →</span></div>
    <div class="sens-help">Minimalny ruch kierunkowy poza konsolidacją, aby wydzielić osobny impuls <b>WZROST (zielony)</b> lub <b>SPADEK (czerwony)</b>. <span class="sens-pts" id="pts_segMoveMult"></span></div>
  </div>

  <div class="sens-legend">
    <span><b style="color:#089981">●</b> WZROST (Uptrend)</span>
    <span><b style="color:#f23645">●</b> SPADEK (Downtrend)</span>
    <span><b style="color:#ffffff">●</b> KONSOLIDACJA (biały box)</span>
    <span><b style="color:#22d3ee">●</b> ZMIENNA (dzielona na U/D/K)</span>
  </div>
  <div id="sensStats"></div>
  <div style="margin-top:10px"><button class="btn-glass" onclick="resetSens()">↺ Przywróć domyślne</button></div>
</div>

<div class="app-shell">
  <div class="top-bar">
    <div class="bar-group">
      <input type="file" id="csvFileInput" accept=".csv,.txt,.tsv" style="display:none" onchange="handleFileSelect(event)">
      <button class="btn-glass primary" onclick="document.getElementById('csvFileInput').click()" title="Wczytaj plik CSV z folderu (lub przeciągnij i upuść)">
        📂 Wczytaj CSV
      </button>
      <select id="tzSelect" class="glass-select" onchange="reprocessTimezone()" title="Konwersja czasu z pliku CSV na czas Nowego Jorku (UTC-4)">
        <option value="auto" selected>AUTO (kalibracja wg ceny wzorcowej)</option>
        <option value="0">CSV: Już w UTC-4 (0h)</option>
        <option value="-7">CSV z MT5 &rarr; UTC-4 (-7h)</option>
        <option value="-6">CSV z MT5 &rarr; UTC-4 (-6h)</option>
        <option value="-4">CSV z UTC &rarr; UTC-4 (-4h)</option>
      </select>
      <span id="datasetStatus" class="status-pill" title="__SOURCE_NAME__">Źródło: __SOURCE_NAME__</span>
    </div>

    <div class="divider"></div>
    <div class="bar-group" title="Punkt wzorcowy: data/godzina, strefa i cena Open świecy o tej godzinie">
      <input type="text" id="calDate" class="glass-input" value="2026-09-17 00:00" style="width:130px" onchange="buildDatasetFromRawRows()">
      <select id="calTz" class="glass-select" onchange="buildDatasetFromRawRows()">
        <option value="2" selected>UTC+2</option>
        <option value="1">UTC+1</option>
        <option value="3">UTC+3</option>
        <option value="0">UTC</option>
        <option value="-4">UTC-4</option>
      </select>
      <input type="number" id="calPrice" class="glass-input" value="28969.6" step="0.1" style="width:90px" onchange="buildDatasetFromRawRows()">
      <button class="btn-glass primary" onclick="buildDatasetFromRawRows()">🔎 Sprawdź czas</button>
      <span id="calStatus" class="status-pill">Kalibracja: --</span>
    </div>

    <div class="divider"></div>

    <div class="bar-group">
      <select id="layoutSelect" class="glass-select" onchange="setLayout(this.value)" title="Układ wykresów (klawisze 1 / 2 / 3)">
        <option value="1">▢ 1 wykres (wybór sesji)</option>
        <option value="2" selected>▯▯ 2 wykresy (Asia + London)</option>
        <option value="3">▯▯▯ 3 wykresy (Asia + London + NY)</option>
      </select>
      <button id="segAllBtn" class="btn-glass" onclick="toggleSegAllMode()" title="Wariant A (Skrót: S): Gdy wyłączone, dzieli na pod-ruchy (Wzrost/Spadek/Konsolidacja) tylko sesje Zmienne. Gdy włączone, dzieli KAŻDĄ sesję na wszystkich wykresach.">
        🔀 3-Stany: Tylko Zmienna (S)
      </button>
      <button id="consBoxBtn" class="btn-glass active-tool" onclick="toggleConsBoxes()" title="Pokazuj wyraźne białe ramki wokół wykrytych stref konsolidacji">
        ⬜ Ramki Kons.
      </button>
    </div>

    <div class="divider"></div>

    <div class="bar-group">
      <button class="btn-glass" onclick="stepDay(-1)" title="Poprzedni dzień (Skrót: A lub Strzałka w lewo)">
        &#8592; Poprz. Dzień (A)
      </button>
      <select id="daySelect" class="glass-select" onchange="selectDay(this.value)" style="min-width: 155px;"></select>
      <button class="btn-glass" onclick="stepDay(1)" title="Następny dzień (Skrót: D lub Strzałka w prawo)">
        Nast. Dzień (D) &#8594;
      </button>
      <button class="btn-glass" onclick="resetAllSessions()" title="Zresetuj widok do pełnej sesji (Skrót: R)">
        🎯 Pełna Sesja / Fit (R)
      </button>
      <input type="number" id="pdfDays" class="glass-input" value="30" min="1" max="90" style="width:54px" title="Ile ostatnich dni wyeksportować do PDF">
      <button id="pdfBtn" class="btn-glass primary" onclick="exportPdf()" title="PDF: Asia (lewy) + London (prawy) dzień po dniu, ostatnie N dni">
        📄 PDF
      </button>
      <button id="sensBtn" class="btn-glass" onclick="toggleSensPanel()" title="Czułość klasyfikacji sesji i konsolidacji – suwaki">⚙ Czułość</button>
      <input type="number" id="ovDays" class="glass-input" value="90" min="5" max="365" style="width:54px" title="Ile ostatnich dni uwzględnić w PDF z nakładkami">
      <button id="ovSegBtn" class="btn-glass active-tool" onclick="toggleOvSegMode()" title="Opcja 3: Koloruj pod-ruchy (Wzrost=zielony, Spadek=czerwony, Konsolidacja=biały) na każdej nałożonej ścieżce w PDF z nakładkami">
        🎨 Nakładki: Segmenty U/D/K
      </button>
      <button id="ovBtn" class="btn-glass primary" onclick="exportOverlayPdf()" title="PDF z nałożonymi sesjami Asia i London, osobno dla każdej kombinacji">
        🧩 PDF Nakładki
      </button>
    </div>

    <div class="divider"></div>

    <div class="bar-group">
      <button id="tool-pan" class="btn-glass active-tool" onclick="setTool('pan')" title="Przesuwanie i skalowanie wykresu (V / ESC)">
        ✋ Ruch
      </button>
      <button id="tool-crosshair" class="btn-glass active-tool" onclick="toggleCrosshair()" title="Celownik ceny i czasu (C)">
        ➕ Celownik
      </button>
      <button id="tool-ruler" class="btn-glass" onclick="setTool('ruler')" title="Miarka punktów, % i liczby świec (M)">
        📏 Miarka Pkt
      </button>
      <button id="tool-rect" class="btn-glass" onclick="setTool('rect')" title="Rysuj prostokąt / strefę (B)">
        ▭ Prostokąt
      </button>
      <button id="tool-hline" class="btn-glass" onclick="setTool('hline')" title="Postaw linię poziomą ceny (H)">
        ━ Linia Poz.
      </button>
      <button id="tool-vline" class="btn-glass" onclick="setTool('vline')" title="Postaw linię pionową godziny (I)">
        ┃ Linia Pion.
      </button>
      <input type="color" id="drawColor" value="#38bdf8" class="color-dot" title="Kolor rysowania">
      <button class="btn-glass" onclick="undoLastDrawing()" title="Cofnij ostatni rysunek (Ctrl+Z)">
        ↩ Cofnij
      </button>
      <button class="btn-glass danger" onclick="clearAllDrawings()" title="Wyczyść wszystkie rysunki">
        🗑 Wyczyść
      </button>
    </div>
  </div>

  <!-- Karty wykresów są generowane w JS (buildPaneCards) -->
  <div class="workspace" id="workspace"></div>
</div>

<script>
const embeddedRows = __EMBEDDED_ROWS_JSON__;
let rawBaseRows = [];
let candles1M = [];
let dailyCandles = [];
let tradingDays = [];
let currentDayIdx = 0;

const TF_MS = {
  '1M': 60 * 1000,
  '5M': 5 * 60 * 1000,
  '15M': 15 * 60 * 1000,
  '1H': 60 * 60 * 1000,
  '4H': 4 * 60 * 60 * 1000,
  '1D': 24 * 60 * 60 * 1000
};

// ===================== DEFINICJE SESJI (czas UTC-4) =====================
const SESSION_DEFS = {
  ASIA: {
    label: 'ASIA SESSION', color: '#a855f7', line: 'rgba(168, 85, 247, 0.85)', def: '18_2',
    options: [
      ['18_2', '18:00 (D-1) – 02:00 (UTC-4)'],
      ['18_0', '18:00 (D-1) – 00:00 (UTC-4)'],
      ['20_0', '20:00 (D-1) – 00:00 (ICT Asia)'],
      ['20_2', '20:00 (D-1) – 02:00 (UTC-4)'],
      ['0_3',  '00:00 – 03:00 (Tylko po północy)']
    ]
  },
  LONDON: {
    label: 'LONDON SESSION', color: '#f59e0b', line: 'rgba(245, 158, 11, 0.85)', def: '2_8',
    options: [
      ['2_8',   '02:00 – 08:00 (Cały London UTC-4)'],
      ['2_9.5', '02:00 – 09:30 (Do otwarcia NY)'],
      ['2_5',   '02:00 – 05:00 (ICT London Killzone)'],
      ['0_8',   '00:00 – 08:00 (Od północy do 08:00)'],
      ['3_8',   '03:00 – 08:00 (UTC-4)']
    ]
  },
  NY: {
    label: 'NEW YORK SESSION', color: '#3b82f6', line: 'rgba(59, 130, 246, 0.85)', def: '8_17',
    options: [
      ['8_17',    '08:00 – 17:00 (Cały NY)'],
      ['9.5_16',  '09:30 – 16:00 (Cash session)'],
      ['7_10',    '07:00 – 10:00 (ICT NY Killzone)'],
      ['8.5_12',  '08:30 – 12:00 (NY AM)'],
      ['9.5_11',  '09:30 – 11:00 (NY Open)'],
      ['13.5_16', '13:30 – 16:00 (NY PM)']
    ]
  }
};

const REF_ROLES = { ASIA: [], LONDON: ['ASIA'], NY: ['ASIA', 'LONDON'] };

const PANE_KEYS = ['p0', 'p1', 'p2'];
const DEFAULT_ROLES = ['ASIA', 'LONDON', 'NY'];
const DEFAULT_TFS = ['5M', '5M', '5M'];
const TF_LIST = ['1D', '4H', '1H', '15M', '5M', '1M'];

const lastWin = { ASIA: SESSION_DEFS.ASIA.def, LONDON: SESSION_DEFS.LONDON.def, NY: SESSION_DEFS.NY.def };

const panes = {};
PANE_KEYS.forEach((k, i) => {
  panes[k] = {
    key: k, role: DEFAULT_ROLES[i], win: SESSION_DEFS[DEFAULT_ROLES[i]].def, tf: DEFAULT_TFS[i],
    sessionBars: [], sessionStartTs: null, sessionEndTs: null,
    viewRangeTs: null, drawings: [], annotations: [], lastHoverIdx: -1, baseShapeCount: 0, ctype: 'line'
  };
});

let layoutMode = 2;
let activeTool = 'pan';
let crosshairEnabled = true;
let lastInteractedPane = 'p0';
let isInternalRelayout = false;
let segAllMode = false;     // Wariant A: false = dziel sesje ZMIENNA, true = dziel KAŻDĄ sesję na U/D/K
let showConsBoxes = true;   // Rysuj wyraźne białe ramki wokół każdego wykrytego odcinka KONSOLIDACJI
let ovSegMode = true;       // Opcja 3: koloruj pod-ruchy U/D/K na ścieżkach w PDF Nakładki

function visiblePaneKeys() { return PANE_KEYS.slice(0, layoutMode); }
function el(id) { return document.getElementById(id); }

function pad2(n) { return n < 10 ? '0' + n : '' + n; }

function tsToTimeStr(ms) {
  const d = new Date(Math.round(ms));
  return d.getUTCFullYear() + '-' +
         pad2(d.getUTCMonth() + 1) + '-' +
         pad2(d.getUTCDate()) + ' ' +
         pad2(d.getUTCHours()) + ':' +
         pad2(d.getUTCMinutes()) + ':' +
         pad2(d.getUTCSeconds());
}

function tsToDateStr(ms) {
  const d = new Date(Math.round(ms));
  return d.getUTCFullYear() + '-' +
         pad2(d.getUTCMonth() + 1) + '-' +
         pad2(d.getUTCDate());
}

function timeStrToTs(val) {
  if (val === null || val === undefined) return NaN;
  if (typeof val === 'number') return val;
  const s = String(val).trim();
  const m = /^(\d{4})[-./](\d{1,2})[-./](\d{1,2})(?:[T\s]+(\d{1,2}):(\d{1,2})(?::(\d{1,2})(?:\.(\d+))?)?)?/.exec(s);
  if (m) {
    return Date.UTC(
      parseInt(m[1], 10), parseInt(m[2], 10) - 1, parseInt(m[3], 10),
      m[4] ? parseInt(m[4], 10) : 0, m[5] ? parseInt(m[5], 10) : 0,
      m[6] ? parseInt(m[6], 10) : 0, m[7] ? parseInt((m[7] + '000').slice(0, 3), 10) : 0
    );
  }
  const p = Date.parse(s);
  return isNaN(p) ? NaN : p;
}

function buildExplicitDateTicks(minTs, maxTs, isDaily = false) {
  const tickvals = [];
  const ticktext = [];
  if (!isFinite(minTs) || !isFinite(maxTs) || maxTs <= minTs) return { tickvals, ticktext };

  const spanMs = maxTs - minTs;
  if (isDaily) {
    const dayStep = Math.max(1, Math.round(spanMs / (86400000 * 8)));
    let cur = Math.floor(minTs / 86400000) * 86400000;
    while (cur <= maxTs) {
      if (cur >= minTs) {
        const dStr = tsToDateStr(cur);
        tickvals.push(tsToTimeStr(cur));
        ticktext.push(`<b>${dStr}</b>`);
      }
      cur += dayStep * 86400000;
    }
    return { tickvals, ticktext };
  }

  const stepOptionsMin = [1, 2, 5, 10, 15, 30, 60, 120, 240];
  const rawStepMin = (spanMs / 60000) / 7;
  let chosenStepMin = 60;
  for (const sMin of stepOptionsMin) {
    if (sMin >= rawStepMin) { chosenStepMin = sMin; break; }
  }
  const stepMs = chosenStepMin * 60000;
  let curTs = Math.ceil(minTs / stepMs) * stepMs;

  while (curTs <= maxTs) {
    const tStr = tsToTimeStr(curTs);
    tickvals.push(tStr);
    ticktext.push(`<b>${tStr.slice(11, 16)}</b><br><span style="font-size:10px;color:#94a3b8">${tStr.slice(0, 10)}</span>`);
    curTs += stepMs;
  }
  return { tickvals, ticktext };
}

// ===================== KALIBRACJA CZASU =====================
const CAL_DISPLAY_TZ = -4;

function getCalibrationRef() {
  const refLocalTs = timeStrToTs(el('calDate').value.trim());
  const refTz = parseFloat(el('calTz').value);
  const price = parseFloat(el('calPrice').value);
  if (isNaN(refLocalTs) || isNaN(refTz) || isNaN(price)) return null;
  const expectedTs = refLocalTs + (CAL_DISPLAY_TZ - refTz) * 3600000;
  return { expectedTs, price };
}

function runTimeCheck() {
  const statusEl = el('calStatus');
  const sel = el('tzSelect').value;
  const ref = getCalibrationRef();
  const setStatus = (txt, color) => { statusEl.textContent = txt; statusEl.title = txt; statusEl.style.color = color; };

  if (!ref) {
    setStatus('Kalibracja: błędne dane wzorcowe', '#f59e0b');
    return sel === 'auto' ? 0 : (parseFloat(sel) || 0);
  }
  const expStr = tsToTimeStr(ref.expectedTs).slice(0, 16);

  if (sel === 'auto') {
    let best = null, matches = 0;
    for (let i = 0; i < rawBaseRows.length; i++) {
      const r = rawBaseRows[i];
      const diff = ref.expectedTs - r[0];
      if (Math.abs(diff) > 14 * 3600000) continue;
      if (Math.abs(r[1] - ref.price) > 0.05) continue;
      if (diff % 1800000 !== 0) continue;
      matches++;
      if (!best || Math.abs(diff) < Math.abs(best.diff)) best = { diff, ts: r[0] };
    }
    if (!best) {
      setStatus(`❌ Nie znaleziono świecy Open=${ref.price} wokół ${expStr}. Użyto 0h – wybierz offset ręcznie.`, '#f23645');
      return 0;
    }
    const offH = best.diff / 3600000;
    setStatus(`✅ AUTO: CSV ${tsToTimeStr(best.ts).slice(0, 16)} → ${expStr} (UTC-4) | offset ${offH > 0 ? '+' : ''}${offH}h` + (matches > 1 ? ` | uwaga: ${matches} dopasowań` : ''), '#089981');
    return offH;
  }

  const offH = parseFloat(sel) || 0;
  const target = ref.expectedTs - offH * 3600000;
  const row = rawBaseRows.find(r => r[0] === target);
  if (row && Math.abs(row[1] - ref.price) <= 0.05) {
    setStatus(`✅ Offset ${offH}h OK: ${expStr} (UTC-4) Open=${row[1]}`, '#089981');
  } else {
    setStatus(`❌ Offset ${offH}h ZŁY: o ${expStr} (UTC-4) Open=${row ? row[1] : 'brak świecy'}, oczekiwano ${ref.price}`, '#f23645');
  }
  return offH;
}

// ===================== KARTY WYKRESÓW =====================
function buildPaneCards() {
  const ws = el('workspace');
  ws.innerHTML = '';
  PANE_KEYS.forEach((k, i) => {
    const p = panes[k];
    const card = document.createElement('div');
    card.className = 'chart-card';
    card.id = 'card_' + k;
    const tfButtons = TF_LIST.map(tf =>
      `<button class="tf-btn${tf === p.tf ? ' active' : ''}" data-tf="${tf}" onclick="changeTimeframe('${k}', '${tf}')">${tf}</button>`
    ).join('');
    card.innerHTML = `
      <div class="chart-header">
        <div class="session-title">
          <select id="role_${k}" class="glass-select role-select" onchange="changeRole('${k}', this.value)" title="Wybór sesji na tym wykresie">
            <option value="ASIA">${i + 1}. ASIA SESSION</option>
            <option value="LONDON">${i + 1}. LONDON SESSION</option>
            <option value="NY">${i + 1}. NEW YORK SESSION</option>
          </select>
          <select id="win_${k}" class="glass-select" onchange="changeWindow('${k}', this.value)"></select>
        </div>
        <div style="display:flex;gap:6px;align-items:center">
          <div class="tf-segmented" id="ct_${k}">
            <button class="tf-btn${p.ctype === 'candle' ? ' active' : ''}" data-ct="candle" onclick="changeChartType('${k}', 'candle')" title="Świece">🕯 Świece</button>
            <button class="tf-btn${p.ctype === 'line' ? ' active' : ''}" data-ct="line" onclick="changeChartType('${k}', 'line')" title="Linia (z podziałem na Wzrost / Spadek / Konsolidację)">📈 Linia</button>
          </div>
          <div class="tf-segmented" id="tf_${k}">${tfButtons}</div>
        </div>
      </div>
      <div class="session-stats-bar">
        <span id="meta_${k}">Zakres sesji: --</span>
        <span id="ohlc_${k}">Najedź na świecę: O:-- H:-- L:-- C:--</span>
      </div>
      <div id="hud_${k}" class="floating-hud"></div>
      <div id="chart_${k}" class="chart-box"></div>`;
    ws.appendChild(card);
    syncPaneControls(k);
  });
  applyLayoutDom();
}

function syncPaneControls(k) {
  const p = panes[k];
  const roleSel = el('role_' + k);
  roleSel.value = p.role;
  roleSel.className = 'glass-select role-select role-' + p.role;
  const winSel = el('win_' + k);
  winSel.innerHTML = SESSION_DEFS[p.role].options.map(o => `<option value="${o[0]}">${o[1]}</option>`).join('');
  winSel.value = p.win;
  const ctGroup = el('ct_' + k);
  if (ctGroup) {
    Array.from(ctGroup.querySelectorAll('.tf-btn')).forEach(btn => {
      btn.classList.toggle('active', btn.dataset.ct === p.ctype);
    });
  }
}

function applyLayoutDom() {
  el('workspace').style.gridTemplateColumns = `repeat(${layoutMode}, minmax(0, 1fr))`;
  PANE_KEYS.forEach((k, i) => {
    el('card_' + k).classList.toggle('hidden', i >= layoutMode);
  });
  el('layoutSelect').value = String(layoutMode);
  if (visiblePaneKeys().indexOf(lastInteractedPane) === -1) lastInteractedPane = 'p0';
}

function setLayout(val) {
  const n = Math.max(1, Math.min(3, parseInt(val, 10) || 2));
  layoutMode = n;
  if (n >= 2) {
    PANE_KEYS.forEach((k, i) => {
      const p = panes[k];
      p.role = DEFAULT_ROLES[i];
      p.win = lastWin[p.role] || SESSION_DEFS[p.role].def;
      syncPaneControls(k);
    });
  }
  applyLayoutDom();
  loadDaySessions(currentDayIdx, true);
  setTimeout(resizeVisibleCharts, 60);
}

function resizeVisibleCharts() {
  visiblePaneKeys().forEach(k => {
    const gd = el('chart_' + k);
    if (gd && gd._fullLayout) Plotly.Plots.resize(gd);
  });
}

function changeRole(k, role) {
  const p = panes[k];
  p.role = role;
  p.win = lastWin[role] || SESSION_DEFS[role].def;
  syncPaneControls(k);
  loadDaySessions(currentDayIdx, true);
}

function changeWindow(k, val) {
  const p = panes[k];
  p.win = val;
  lastWin[p.role] = val;
  loadDaySessions(currentDayIdx, true);
}

function toggleSegAllMode() {
  segAllMode = !segAllMode;
  const btn = el('segAllBtn');
  btn.classList.toggle('active-tool', segAllMode);
  btn.innerHTML = segAllMode
    ? '🔀 3-Stany: WSZYSTKIE (U/D/K)'
    : '🔀 3-Stany: Tylko Zmienna (S)';

  if (segAllMode) {
    PANE_KEYS.forEach(k => {
      panes[k].ctype = 'line';
      syncPaneControls(k);
    });
  }
  rerenderVisible();
}

function toggleConsBoxes() {
  showConsBoxes = !showConsBoxes;
  el('consBoxBtn').classList.toggle('active-tool', showConsBoxes);
  rerenderVisible();
}

function toggleOvSegMode() {
  ovSegMode = !ovSegMode;
  const btn = el('ovSegBtn');
  btn.classList.toggle('active-tool', ovSegMode);
  btn.innerHTML = ovSegMode
    ? '🎨 Nakładki: Segmenty U/D/K'
    : '🎨 Nakładki: 1 Kolor';
}

function getWinVal(role) {
  const keys = visiblePaneKeys();
  for (let i = 0; i < keys.length; i++) {
    if (panes[keys[i]].role === role) return panes[keys[i]].win;
  }
  return lastWin[role] || SESSION_DEFS[role].def;
}

function getSessionWindowTs(dateStr, role, winVal) {
  const dayMidnightTs = timeStrToTs(dateStr + ' 00:00:00');
  const parts = String(winVal).split('_').map(Number);
  const startH = parts[0], endH = parts[1];
  if (role === 'ASIA' && startH >= 12) {
    const prevNightMidnightTs = dayMidnightTs - 86400 * 1000;
    return [prevNightMidnightTs + startH * 3600 * 1000, dayMidnightTs + endH * 3600 * 1000];
  }
  return [dayMidnightTs + startH * 3600 * 1000, dayMidnightTs + endH * 3600 * 1000];
}

function getSessionRange(role, dateStr) {
  const [s, e] = getSessionWindowTs(dateStr, role, getWinVal(role));
  const slice = extractAndAggregateSession(s, e, '1M');
  if (slice.length === 0) return null;
  let hi = -Infinity, lo = Infinity;
  for (let i = 0; i < slice.length; i++) {
    if (slice[i].h > hi) hi = slice[i].h;
    if (slice[i].l < lo) lo = slice[i].l;
  }
  return (isFinite(hi) && isFinite(lo)) ? { high: hi, low: lo } : null;
}

function buildDatasetFromRawRows() {
  if (!rawBaseRows || rawBaseRows.length === 0) return;

  const offsetHours = runTimeCheck();
  const offsetMs = offsetHours * 3600 * 1000;

  refRangeCache = {};
  const sorted = rawBaseRows.slice().sort((a, b) => a[0] - b[0]);
  candles1M = new Array(sorted.length);
  const dayMap = new Map();

  for (let i = 0; i < sorted.length; i++) {
    const r = sorted[i];
    const ts = r[0] + offsetMs;
    const timeStr = tsToTimeStr(ts);
    const dateStr = timeStr.slice(0, 10);
    const hour = parseInt(timeStr.slice(11, 13), 10);

    candles1M[i] = {
      ts, timeStr, dateStr, hour,
      o: +Number(r[1]).toFixed(2), h: +Number(r[2]).toFixed(2),
      l: +Number(r[3]).toFixed(2), c: +Number(r[4]).toFixed(2)
    };

    if (hour >= 0 && hour <= 8) {
      dayMap.set(dateStr, (dayMap.get(dateStr) || 0) + 1);
    }
  }

  if (dayMap.size === 0) {
    for (let i = 0; i < candles1M.length; i++) dayMap.set(candles1M[i].dateStr, 1);
  }

  tradingDays = Array.from(dayMap.keys()).sort();

  const byDate = new Map();
  for (let i = 0; i < candles1M.length; i++) {
    const c = candles1M[i];
    let d = byDate.get(c.dateStr);
    if (!d) {
      const dTs = timeStrToTs(c.dateStr + ' 00:00:00');
      d = { ts: dTs, timeStr: tsToTimeStr(dTs), dateStr: c.dateStr, o: c.o, h: c.h, l: c.l, c: c.c };
      byDate.set(c.dateStr, d);
    } else {
      if (c.h > d.h) d.h = c.h;
      if (c.l < d.l) d.l = c.l;
      d.c = c.c;
    }
  }
  dailyCandles = Array.from(byDate.values());

  populateDaySelect();
  currentDayIdx = tradingDays.length - 1;
  el('daySelect').value = currentDayIdx;
  loadDaySessions(currentDayIdx, true);
}

function populateDaySelect() {
  const sel = el('daySelect');
  sel.innerHTML = '';
  const weekdays = ['Niedz', 'Pon', 'Wt', 'Śr', 'Czw', 'Pt', 'Sob'];
  const frag = document.createDocumentFragment();
  tradingDays.forEach((dStr, idx) => {
    const opt = document.createElement('option');
    opt.value = idx;
    const dObj = new Date(timeStrToTs(dStr + ' 00:00:00'));
    opt.text = `📅 ${dStr} (${weekdays[dObj.getUTCDay()]})`;
    frag.appendChild(opt);
  });
  sel.appendChild(frag);
}

function extractAndAggregateSession(startTs, endTs, tf) {
  if (candles1M.length === 0) return [];
  let lo = 0, hi = candles1M.length - 1, startIdx = 0;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (candles1M[mid].ts < startTs) { startIdx = mid; lo = mid + 1; }
    else { hi = mid - 1; }
  }

  const rawSlice = [];
  for (let i = startIdx; i < candles1M.length; i++) {
    const c = candles1M[i];
    if (c.ts > endTs) break;
    if (c.ts >= startTs) rawSlice.push(c);
  }

  if (tf === '1M' || rawSlice.length === 0) return rawSlice;

  const bucketMs = TF_MS[tf];
  const agg = [];
  let curBucket = null, curBar = null;
  for (let i = 0; i < rawSlice.length; i++) {
    const c = rawSlice[i];
    const bTs = Math.floor(c.ts / bucketMs) * bucketMs;
    if (bTs !== curBucket) {
      if (curBar) agg.push(curBar);
      curBucket = bTs;
      curBar = { ts: bTs, timeStr: tsToTimeStr(bTs), dateStr: c.dateStr, o: c.o, h: c.h, l: c.l, c: c.c };
    } else {
      if (c.h > curBar.h) curBar.h = c.h;
      if (c.l < curBar.l) curBar.l = c.l;
      curBar.c = c.c;
    }
  }
  if (curBar) agg.push(curBar);
  return agg;
}

function loadDaySessions(dayIdx, resetViewRange = true) {
  if (tradingDays.length === 0) return;
  currentDayIdx = Math.max(0, Math.min(tradingDays.length - 1, parseInt(dayIdx, 10)));
  el('daySelect').value = currentDayIdx;
  const dateStr = tradingDays[currentDayIdx];
  if (el('sensPanel') && el('sensPanel').classList.contains('open')) refreshSensPanel();

  return Promise.all(visiblePaneKeys().map(paneKey => {
    const pane = panes[paneKey];
    const [sTs, eTs] = getSessionWindowTs(dateStr, pane.role, pane.win);
    pane.sessionStartTs = sTs;
    pane.sessionEndTs = eTs;
    if (resetViewRange) pane.viewRangeTs = [sTs, eTs];
    return renderSessionPane(paneKey, true);
  }));
}

function formatSegmentsHtml(segs, bars) {
  if (!segs || segs.length === 0 || !bars || bars.length === 0) return '';
  const shortLbl = { UP: 'WZROST', DOWN: 'SPADEK', CONS: 'KONS' };
  const parts = segs.map(sg => {
    if (sg.cls === 'CONS') {
      const mins = Math.round((bars[sg.e].ts - bars[sg.s].ts) / 60000);
      return `<span class="seg-seq-chip" style="color:#ffffff;border:1px solid rgba(255,255,255,0.55);background:rgba(255,255,255,0.12)">KONS (${mins}m)</span>`;
    }
    const net = bars[sg.e].c - bars[sg.s].c;
    const sign = net >= 0 ? '+' : '';
    return `<span class="seg-seq-chip" style="color:${CLS_COLORS[sg.cls]};border:1px solid rgba(${CLS_RGBA[sg.cls]},0.45)">${shortLbl[sg.cls]} ${sign}${Math.round(net)}p</span>`;
  });
  return ` | Ruchy (${segs.length}): ` + parts.join('<span style="color:#64748b">&rarr;</span>');
}

function renderSessionPane(paneKey, autoFitY = true) {
  const pane = panes[paneKey];
  const gd = el('chart_' + paneKey);
  if (!gd || tradingDays.length === 0) return;
  if (visiblePaneKeys().indexOf(paneKey) === -1) return;

  const dateStr = tradingDays[currentDayIdx];
  const isDailyTf = pane.tf === '1D';

  let bars = [];
  let minVisTs = pane.viewRangeTs ? pane.viewRangeTs[0] : pane.sessionStartTs;
  let maxVisTs = pane.viewRangeTs ? pane.viewRangeTs[1] : pane.sessionEndTs;

  if (isDailyTf) {
    const dIdx = dailyCandles.findIndex(d => d.dateStr === dateStr);
    const fromI = Math.max(0, (dIdx === -1 ? dailyCandles.length - 1 : dIdx) - 20);
    const toI = Math.min(dailyCandles.length - 1, fromI + 25);
    bars = dailyCandles.slice(fromI, toI + 1);
    if (bars.length > 0) {
      minVisTs = bars[0].ts - 12 * 3600 * 1000;
      maxVisTs = bars[bars.length - 1].ts + 12 * 3600 * 1000;
    }
  } else {
    bars = extractAndAggregateSession(pane.sessionStartTs, pane.sessionEndTs, pane.tf);
  }

  pane.sessionBars = bars;

  const raw1MSession = extractAndAggregateSession(pane.sessionStartTs, pane.sessionEndTs, '1M');
  let sessHigh = -Infinity, sessLow = Infinity;
  let sessOpen = NaN, sessClose = NaN;
  if (raw1MSession.length > 0) {
    sessOpen = raw1MSession[0].o;
    sessClose = raw1MSession[raw1MSession.length - 1].c;
    for (let i = 0; i < raw1MSession.length; i++) {
      if (raw1MSession[i].h > sessHigh) sessHigh = raw1MSession[i].h;
      if (raw1MSession[i].l < sessLow) sessLow = raw1MSession[i].l;
    }
  }

  const refs = [];
  if (!isDailyTf) {
    (REF_ROLES[pane.role] || []).forEach(refRole => {
      const rng = getSessionRange(refRole, dateStr);
      if (rng) refs.push({ role: refRole, high: rng.high, low: rng.low });
    });
  }

  const cls = classifyBars(raw1MSession, pane.role, pane.win);
  const useSubSegments = !isDailyTf && bars.length >= 2 && cls && (cls.cls === 'VOL' || segAllMode);
  const segments = useSubSegments ? segmentSessionBars(bars, pane.role, pane.win) : null;

  const clsHtml = cls
    ? ` | <b style="color:${CLS_COLORS[cls.cls]}">${CLS_LABELS[cls.cls]}</b> <span style="color:#94a3b8">(O–C: <b>${Math.abs(cls.net).toFixed(1)}p</b> • poza O–C: ↑+${cls.upEx.toFixed(0)}p / ↓-${cls.dnEx.toFixed(0)}p)</span>`
    : '';
  const segHtml = segments ? formatSegmentsHtml(segments, bars) : '';

  const metaEl = el('meta_' + paneKey);
  if (isFinite(sessHigh) && isFinite(sessLow)) {
    const rngPts = (sessHigh - sessLow).toFixed(2);
    const sTimeLabel = tsToTimeStr(pane.sessionStartTs).slice(0, 16);
    const eTimeLabel = tsToTimeStr(pane.sessionEndTs).slice(0, 16);
    metaEl.innerHTML =
      `<b>${pane.role} (${sTimeLabel} &rarr; ${eTimeLabel})</b> | H:<b style="color:#089981">${sessHigh.toFixed(2)}</b> L:<b style="color:#f23645">${sessLow.toFixed(2)}</b> (<b style="color:#38bdf8">${rngPts}p</b>)${clsHtml}${segHtml}`;
  } else {
    metaEl.innerHTML = `<span style="color:#f23645">Brak świec w tym oknie sesji dla dnia ${dateStr}</span>`;
  }

  const xArr = bars.map(b => b.timeStr);
  const oArr = bars.map(b => b.o);
  const hArr = bars.map(b => b.h);
  const lArr = bars.map(b => b.l);
  const cArr = bars.map(b => b.c);

  let yMin = Infinity, yMax = -Infinity;
  for (let i = 0; i < bars.length; i++) {
    if (bars[i].ts >= minVisTs && bars[i].ts <= maxVisTs) {
      if (bars[i].l < yMin) yMin = bars[i].l;
      if (bars[i].h > yMax) yMax = bars[i].h;
    }
  }
  if (!isFinite(yMin) || !isFinite(yMax)) {
    for (let i = 0; i < bars.length; i++) {
      if (bars[i].l < yMin) yMin = bars[i].l;
      if (bars[i].h > yMax) yMax = bars[i].h;
    }
  }
  refs.forEach(r => {
    if (r.low < yMin) yMin = r.low;
    if (r.high > yMax) yMax = r.high;
  });
  if (!isFinite(yMin)) { yMin = 20000; yMax = 20100; }
  const padY = Math.max(4, (yMax - yMin) * 0.10);

  let yRange = [yMin - padY, yMax + padY];
  if (!autoFitY && gd._fullLayout && gd._fullLayout.yaxis && gd._fullLayout.yaxis.range) {
    yRange = gd._fullLayout.yaxis.range.slice();
  }

  const allShapes = [];
  const allAnnotations = [];

  // Strefa Open–Close całej sesji (delikatne odniesienie w tle)
  if (!isDailyTf && isFinite(sessOpen) && isFinite(sessClose)) {
    const ocTop = Math.max(sessOpen, sessClose);
    const ocBot = Math.min(sessOpen, sessClose);
    const ocRgb = cls ? CLS_RGBA[cls.cls] : '148, 163, 184';
    allShapes.push(
      {
        type: 'rect', xref: 'paper', yref: 'y',
        x0: 0, x1: 1, y0: ocBot, y1: ocTop,
        fillcolor: `rgba(${ocRgb}, 0.045)`,
        line: { color: `rgba(${ocRgb}, 0.28)`, width: 1, dash: 'dashdot' }
      }
    );
    allAnnotations.push(
      {
        xref: 'paper', yref: 'y', x: 0.01, y: sessOpen, xanchor: 'left', yshift: sessOpen >= sessClose ? 8 : -8,
        text: `OPEN: ${sessOpen.toFixed(2)}`, showarrow: false,
        font: { size: 9.5, color: '#94a3b8' }, bgcolor: 'rgba(15, 23, 42, 0.72)', borderpad: 1.5
      },
      {
        xref: 'paper', yref: 'y', x: 0.99, y: sessClose, xanchor: 'right', yshift: sessClose >= sessOpen ? 8 : -8,
        text: `CLOSE: ${sessClose.toFixed(2)}`, showarrow: false,
        font: { size: 9.5, color: '#e2e8f0' }, bgcolor: 'rgba(15, 23, 42, 0.72)', borderpad: 1.5
      }
    );
  }

  // Wyraźne zaznaczanie każdego odcinka KONSOLIDACJI białą ramką (boxem) wraz z etykietą
  if (segments && segments.length > 0) {
    segments.forEach((sg, idx) => {
      const x0 = bars[sg.s].timeStr;
      const x1 = bars[sg.e].timeStr;
      if (idx > 0) {
        allShapes.push({
          type: 'line', xref: 'x', yref: 'paper',
          x0: x0, x1: x0, y0: 0, y1: 1,
          line: { color: 'rgba(148, 163, 184, 0.20)', width: 1, dash: 'dot' }
        });
      }
      if (sg.cls === 'CONS' && showConsBoxes) {
        let boxHi = -Infinity, boxLo = Infinity;
        for (let k = sg.s; k <= sg.e; k++) {
          const vHi = pane.ctype === 'candle' ? bars[k].h : bars[k].c;
          const vLo = pane.ctype === 'candle' ? bars[k].l : bars[k].c;
          if (vHi > boxHi) boxHi = vHi;
          if (vLo < boxLo) boxLo = vLo;
        }
        const padBox = Math.max(1.5, (sessHigh - sessLow) * 0.012);
        const mins = Math.round((bars[sg.e].ts - bars[sg.s].ts) / 60000);
        const spanPts = Math.round(boxHi - boxLo);
        allShapes.push({
          type: 'rect', xref: 'x', yref: 'y',
          x0: x0, x1: x1, y0: boxLo - padBox, y1: boxHi + padBox,
          fillcolor: 'rgba(255, 255, 255, 0.11)',
          line: { color: 'rgba(255, 255, 255, 0.72)', width: 1.4, dash: 'dot' }
        });
        const midIdx = Math.floor((sg.s + sg.e) / 2);
        allAnnotations.push({
          xref: 'x', yref: 'y', x: bars[midIdx].timeStr, y: boxHi + padBox,
          yshift: 9, showarrow: false,
          text: `<b>KONS (${mins}m • ${spanPts}p)</b>`,
          font: { size: 9.5, color: '#ffffff' },
          bgcolor: 'rgba(15, 23, 42, 0.88)',
          bordercolor: 'rgba(255, 255, 255, 0.45)',
          borderwidth: 1,
          borderpad: 2
        });
      }
    });
  } else if (!isDailyTf && cls && cls.cls === 'CONS' && showConsBoxes && bars.length > 1) {
    // Gdy cała sesja jest jedną KONSOLIDACJĄ (a segAllMode jest wyłączony)
    const mins = Math.round((bars[bars.length - 1].ts - bars[0].ts) / 60000);
    const spanPts = Math.round(sessHigh - sessLow);
    allShapes.push({
      type: 'rect', xref: 'x', yref: 'y',
      x0: bars[0].timeStr, x1: bars[bars.length - 1].timeStr, y0: sessLow, y1: sessHigh,
      fillcolor: 'rgba(255, 255, 255, 0.09)',
      line: { color: 'rgba(255, 255, 255, 0.65)', width: 1.4, dash: 'dot' }
    });
    const midIdx = Math.floor(bars.length / 2);
    allAnnotations.push({
      xref: 'x', yref: 'y', x: bars[midIdx].timeStr, y: sessHigh,
      yshift: 9, showarrow: false,
      text: `<b>KONSOLIDACJA SESJI (${mins}m • ${spanPts}p)</b>`,
      font: { size: 10, color: '#ffffff' },
      bgcolor: 'rgba(15, 23, 42, 0.88)',
      bordercolor: 'rgba(255, 255, 255, 0.45)',
      borderwidth: 1,
      borderpad: 2
    });
  }

  // Własne High/Low sesji
  if (!isDailyTf && isFinite(sessHigh) && isFinite(sessLow)) {
    const colLine = pane.role === 'ASIA' ? 'rgba(168, 85, 247, 0.55)'
                  : (pane.role === 'LONDON' ? 'rgba(245, 158, 11, 0.55)' : 'rgba(59, 130, 246, 0.55)');
    allShapes.push(
      { type: 'line', xref: 'paper', yref: 'y', x0: 0, x1: 1, y0: sessHigh, y1: sessHigh, line: { color: colLine, width: 1.2, dash: 'dot' } },
      { type: 'line', xref: 'paper', yref: 'y', x0: 0, x1: 1, y0: sessLow, y1: sessLow, line: { color: colLine, width: 1.2, dash: 'dot' } }
    );
    allAnnotations.push(
      { xref: 'paper', yref: 'y', x: 0.01, y: sessHigh, xanchor: 'left', yshift: 9, text: `${pane.role} HIGH: ${sessHigh.toFixed(2)}`, showarrow: false, font: { size: 10, color: '#cbd5e1' }, bgcolor: 'rgba(15, 23, 42, 0.75)', borderpad: 2 },
      { xref: 'paper', yref: 'y', x: 0.01, y: sessLow, xanchor: 'left', yshift: -9, text: `${pane.role} LOW: ${sessLow.toFixed(2)}`, showarrow: false, font: { size: 10, color: '#cbd5e1' }, bgcolor: 'rgba(15, 23, 42, 0.75)', borderpad: 2 }
    );
  }

  // Linie odniesienia innych sesji
  refs.forEach(r => {
    const def = SESSION_DEFS[r.role];
    allShapes.push(
      { type: 'line', xref: 'paper', yref: 'y', x0: 0, x1: 1, y0: r.high, y1: r.high, line: { color: def.line, width: 1.4, dash: 'dash' } },
      { type: 'line', xref: 'paper', yref: 'y', x0: 0, x1: 1, y0: r.low, y1: r.low, line: { color: def.line, width: 1.4, dash: 'dash' } }
    );
    allAnnotations.push(
      { xref: 'paper', yref: 'y', x: 0.99, y: r.high, xanchor: 'right', yshift: 9, text: `<b>${r.role} HIGH: ${r.high.toFixed(2)}</b>`, showarrow: false, font: { size: 10, color: def.color }, bgcolor: 'rgba(15, 23, 42, 0.8)', borderpad: 2 },
      { xref: 'paper', yref: 'y', x: 0.99, y: r.low, xanchor: 'right', yshift: -9, text: `<b>${r.role} LOW: ${r.low.toFixed(2)}</b>`, showarrow: false, font: { size: 10, color: def.color }, bgcolor: 'rgba(15, 23, 42, 0.8)', borderpad: 2 }
    );
  });

  pane.baseShapeCount = allShapes.length;

  for (const s of pane.drawings) allShapes.push(s);
  for (const a of pane.annotations) allAnnotations.push(a);

  const { tickvals, ticktext } = buildExplicitDateTicks(minVisTs, maxVisTs, isDailyTf);

  const traces = [];
  if (pane.ctype === 'line') {
    if (segments && segments.length > 0) {
      traces.push({
        x: xArr, y: cArr, type: 'scatter', mode: 'lines', name: `${pane.role} ${pane.tf}`,
        line: { color: 'rgba(0,0,0,0)', width: 1 }, hoverinfo: 'none'
      });
      ['UP', 'DOWN', 'CONS'].forEach(kCls => {
        const sx = [], sy = [];
        for (let i = 0; i < segments.length; i++) {
          const sg = segments[i];
          if (sg.cls !== kCls) continue;
          for (let j = sg.s; j <= sg.e; j++) {
            sx.push(xArr[j]);
            sy.push(cArr[j]);
          }
          sx.push(null);
          sy.push(null);
        }
        if (sx.length > 0) {
          traces.push({
            x: sx, y: sy, type: 'scatter', mode: 'lines',
            line: { color: CLS_COLORS[kCls], width: kCls === 'CONS' ? 2.8 : 2.3 },
            hoverinfo: 'skip', showlegend: false
          });
        }
      });
    } else {
      const lineColor = (cls && !isDailyTf) ? CLS_COLORS[cls.cls] : '#38bdf8';
      traces.push({
        x: xArr, y: cArr, type: 'scatter', mode: 'lines', name: `${pane.role} ${pane.tf}`,
        line: { color: lineColor, width: 2.2 }, hoverinfo: 'none'
      });
    }
  } else {
    traces.push({
      x: xArr, open: oArr, high: hArr, low: lArr, close: cArr,
      type: 'candlestick', name: `${pane.role} ${pane.tf}`,
      increasing: { line: { color: '#089981', width: 1.2 }, fillcolor: '#089981' },
      decreasing: { line: { color: '#f23645', width: 1.2 }, fillcolor: '#f23645' },
      hoverinfo: 'none'
    });
  }

  const dragMode = (activeTool === 'ruler' || activeTool === 'rect') ? 'drawrect' : 'pan';

  const layout = {
    dragmode: dragMode,
    template: 'plotly_dark',
    paper_bgcolor: '#0c101a',
    plot_bgcolor: '#0c101a',
    margin: { l: 10, r: 70, t: 10, b: 58 },
    showlegend: false,
    newshape: {
      line: { color: activeTool === 'ruler' ? '#38bdf8' : el('drawColor').value, width: 1.5, dash: activeTool === 'ruler' ? 'dot' : 'solid' },
      fillcolor: activeTool === 'ruler' ? 'rgba(56, 189, 248, 0.15)' : hexToRgba(el('drawColor').value, 0.16)
    },
    xaxis: {
      type: 'date',
      rangeslider: { visible: false },
      range: [tsToTimeStr(minVisTs), tsToTimeStr(maxVisTs)],
      tickmode: 'array',
      tickvals: tickvals,
      ticktext: ticktext,
      tickangle: 0,
      gridcolor: '#171e2e',
      linecolor: '#2a344a',
      tickfont: { size: 11, color: '#e2e8f0' },
      showspikes: crosshairEnabled,
      spikemode: 'across',
      spikesnap: 'cursor',
      spikecolor: '#787b86',
      spikethickness: 1,
      spikedash: 'solid',
      fixedrange: false
    },
    yaxis: {
      side: 'right',
      range: yRange,
      gridcolor: '#171e2e',
      linecolor: '#2a344a',
      tickfont: { size: 11, color: '#cbd5e1' },
      showspikes: crosshairEnabled,
      spikemode: 'across',
      spikesnap: 'cursor',
      spikecolor: '#787b86',
      spikethickness: 1,
      spikedash: 'solid',
      fixedrange: false
    },
    shapes: allShapes,
    annotations: allAnnotations
  };

  isInternalRelayout = true;
  return Plotly.react(gd, traces, layout, { scrollZoom: true, displayModeBar: false, responsive: true }).then(() => {
    isInternalRelayout = false;
    attachPaneEvents(paneKey);
  });
}

function saveCurrentCameraRange(paneKey) {
  const pane = panes[paneKey];
  const gd = el('chart_' + paneKey);
  if (gd && gd._fullLayout && gd._fullLayout.xaxis && gd._fullLayout.xaxis.range) {
    const r0 = timeStrToTs(gd._fullLayout.xaxis.range[0]);
    const r1 = timeStrToTs(gd._fullLayout.xaxis.range[1]);
    if (!isNaN(r0) && !isNaN(r1) && r1 > r0) pane.viewRangeTs = [r0, r1];
  }
}

function changeTimeframe(paneKey, newTf) {
  const pane = panes[paneKey];
  if (pane.tf === newTf) return;
  if (pane.tf !== '1D') saveCurrentCameraRange(paneKey);
  const wasDaily = pane.tf === '1D';
  pane.tf = newTf;
  if (wasDaily && newTf !== '1D') pane.viewRangeTs = [pane.sessionStartTs, pane.sessionEndTs];

  const group = el('tf_' + paneKey);
  Array.from(group.querySelectorAll('.tf-btn')).forEach(btn => {
    btn.classList.toggle('active', btn.dataset.tf === newTf);
  });
  renderSessionPane(paneKey, true);
}

function attachPaneEvents(paneKey) {
  const pane = panes[paneKey];
  const gd = el('chart_' + paneKey);
  if (!gd || gd._eventsAttached) return;
  gd._eventsAttached = true;

  const ohlcEl = el('ohlc_' + paneKey);

  gd.on('plotly_hover', (data) => {
    lastInteractedPane = paneKey;
    if (!data.points || data.points.length === 0) return;
    const pt = data.points[0];
    if (pt.pointIndex === pane.lastHoverIdx) return;
    pane.lastHoverIdx = pt.pointIndex;
    if (pt.open === undefined) {
      const bb = pane.sessionBars[pt.pointIndex];
      if (!bb) return;
      pt.open = bb.o; pt.high = bb.h; pt.low = bb.l; pt.close = bb.c; pt.x = bb.timeStr;
    }

    const diff = pt.close - pt.open;
    const rng = pt.high - pt.low;
    const col = diff >= 0 ? '#089981' : '#f23645';
    ohlcEl.innerHTML =
      `🕒 <b>${pt.x}</b> | O:<b>${Number(pt.open).toFixed(2)}</b> H:<b>${Number(pt.high).toFixed(2)}</b> L:<b>${Number(pt.low).toFixed(2)}</b> C:<b style="color:${col}">${Number(pt.close).toFixed(2)}</b> <span style="color:${col}">(${diff >= 0 ? '+' : ''}${diff.toFixed(2)}p)</span> Zakres:<b>${rng.toFixed(2)}p</b>`;
  });

  gd.on('plotly_relayout', (ev) => {
    if (isInternalRelayout) return;
    lastInteractedPane = paneKey;

    if (ev['shapes'] || Object.keys(ev).some(k => k.startsWith('shapes['))) {
      const allCurrentShapes = (gd.layout && gd.layout.shapes) ? gd.layout.shapes.slice() : [];
      if (allCurrentShapes.length > pane.baseShapeCount + pane.drawings.length) {
        const newest = allCurrentShapes[allCurrentShapes.length - 1];
        handleNewDrawnShape(paneKey, newest);
        return;
      }
    }

    let x0 = ev['xaxis.range[0]'] !== undefined ? ev['xaxis.range[0]'] : (ev['xaxis.range'] && ev['xaxis.range'][0]);
    let x1 = ev['xaxis.range[1]'] !== undefined ? ev['xaxis.range[1]'] : (ev['xaxis.range'] && ev['xaxis.range'][1]);

    if (x0 !== undefined && x1 !== undefined) {
      const t0 = timeStrToTs(x0);
      const t1 = timeStrToTs(x1);
      if (!isNaN(t0) && !isNaN(t1) && t1 > t0) {
        pane.viewRangeTs = [t0, t1];
        const { tickvals, ticktext } = buildExplicitDateTicks(t0, t1, pane.tf === '1D');
        isInternalRelayout = true;
        Plotly.relayout(gd, { 'xaxis.tickvals': tickvals, 'xaxis.ticktext': ticktext }).then(() => {
          isInternalRelayout = false;
        });
      }
    }
  });

  gd.addEventListener('mousedown', (e) => {
    lastInteractedPane = paneKey;
    if (activeTool !== 'hline' && activeTool !== 'vline') return;
    if (e.button !== 0) return;

    const bbox = gd.getBoundingClientRect();
    const xaxis = gd._fullLayout.xaxis;
    const yaxis = gd._fullLayout.yaxis;
    const px = e.clientX - bbox.left - gd._fullLayout.margin.l;
    const py = e.clientY - bbox.top - gd._fullLayout.margin.t;
    if (px < 0 || py < 0 || px > xaxis._length || py > yaxis._length) return;

    const clickedTs = xaxis.p2c ? xaxis.p2c(px) : xaxis.p2d(px);
    const clickedPrice = yaxis.p2c ? yaxis.p2c(py) : yaxis.p2d(py);
    const color = el('drawColor').value;

    if (activeTool === 'hline' && !isNaN(clickedPrice)) {
      const priceRounded = +Number(clickedPrice).toFixed(2);
      pane.drawings.push({ type: 'line', xref: 'paper', yref: 'y', x0: 0, x1: 1, y0: priceRounded, y1: priceRounded, line: { color: color, width: 1.8, dash: 'dash' } });
      pane.annotations.push({ xref: 'paper', yref: 'y', x: 0.995, y: priceRounded, xanchor: 'right', yshift: 10, text: `<b>${priceRounded.toFixed(2)}</b>`, showarrow: false, bgcolor: color, borderpad: 3, font: { color: '#080b12', size: 11 } });
      renderSessionPane(paneKey, false);
    } else if (activeTool === 'vline') {
      const tsNum = typeof clickedTs === 'number' ? clickedTs : timeStrToTs(clickedTs);
      const timeStr = tsToTimeStr(tsNum);
      pane.drawings.push({ type: 'line', xref: 'x', yref: 'paper', x0: timeStr, x1: timeStr, y0: 0, y1: 1, line: { color: color, width: 1.8, dash: 'dot' } });
      pane.annotations.push({ xref: 'x', yref: 'paper', x: timeStr, y: 0.97, text: `<b>${timeStr.slice(11, 16)} (${timeStr.slice(0, 10)})</b>`, showarrow: false, bgcolor: color, borderpad: 3, font: { color: '#080b12', size: 10.5 } });
      renderSessionPane(paneKey, false);
    }
  });
}

function handleNewDrawnShape(paneKey, shape) {
  const pane = panes[paneKey];
  const color = el('drawColor').value;
  const t0 = timeStrToTs(shape.x0), t1 = timeStrToTs(shape.x1);
  const p0 = parseFloat(shape.y0), p1 = parseFloat(shape.y1);

  if (activeTool === 'ruler') {
    const diffPts = p1 - p0;
    const pct = p0 !== 0 ? ((diffPts / p0) * 100).toFixed(2) : '0.00';
    const sign = diffPts >= 0 ? '+' : '';
    const minT = Math.min(t0, t1), maxT = Math.max(t0, t1);
    let barCount = 0;
    for (let i = 0; i < pane.sessionBars.length; i++) {
      if (pane.sessionBars[i].ts >= minT && pane.sessionBars[i].ts <= maxT) barCount++;
    }
    const minsTotal = Math.round((maxT - minT) / 60000);
    const durStr = minsTotal >= 60 ? `${Math.floor(minsTotal / 60)}h ${minsTotal % 60}m` : `${minsTotal}m`;
    const isUp = diffPts >= 0;
    const badgeColor = isUp ? '#089981' : '#f23645';

    shape.fillcolor = isUp ? 'rgba(8, 153, 129, 0.16)' : 'rgba(242, 54, 69, 0.16)';
    shape.line = { color: badgeColor, width: 1.5, dash: 'dot' };
    pane.drawings.push(shape);
    pane.drawings.push({ type: 'line', xref: 'x', yref: 'y', x0: tsToTimeStr(t0), y0: p0, x1: tsToTimeStr(t1), y1: p1, line: { color: badgeColor, width: 2 } });
    pane.annotations.push({
      x: tsToTimeStr((t0 + t1) / 2), y: Math.max(p0, p1), xref: 'x', yref: 'y', yshift: 14,
      text: `<b>${sign}${diffPts.toFixed(2)} pkt (${sign}${pct}%) | ${barCount} świec (${durStr})</b>`,
      showarrow: false, bgcolor: badgeColor, borderpad: 4, font: { color: '#ffffff', size: 11 }
    });

    const hud = el('hud_' + paneKey);
    hud.style.display = 'block';
    hud.innerHTML = `📏 <b>Pomiar:</b> ${sign}${diffPts.toFixed(2)} pkt (${sign}${pct}%) • ${barCount} świec (${durStr})`;
  } else {
    shape.fillcolor = hexToRgba(color, 0.18);
    shape.line = { color: color, width: 1.5 };
    pane.drawings.push(shape);
  }
  renderSessionPane(paneKey, false);
}

function stepDay(delta) {
  if (tradingDays.length === 0) return;
  const nextIdx = Math.max(0, Math.min(tradingDays.length - 1, currentDayIdx + delta));
  loadDaySessions(nextIdx, true);
}

function selectDay(val) { loadDaySessions(parseInt(val, 10), true); }
function resetAllSessions() { loadDaySessions(currentDayIdx, true); }
function reprocessTimezone() { buildDatasetFromRawRows(); }

function setTool(toolName) {
  activeTool = toolName;
  ['pan', 'ruler', 'rect', 'hline', 'vline'].forEach(t => {
    const btn = el('tool-' + t);
    if (btn) btn.classList.toggle('active-tool', t === toolName);
  });
  visiblePaneKeys().forEach(k => { saveCurrentCameraRange(k); renderSessionPane(k, false); });
}

function toggleCrosshair() {
  crosshairEnabled = !crosshairEnabled;
  el('tool-crosshair').classList.toggle('active-tool', crosshairEnabled);
  visiblePaneKeys().forEach(k => { saveCurrentCameraRange(k); renderSessionPane(k, false); });
}

function undoLastDrawing() {
  const pane = panes[lastInteractedPane];
  if (pane.drawings.length > 0) pane.drawings.pop();
  if (pane.annotations.length > 0) pane.annotations.pop();
  saveCurrentCameraRange(lastInteractedPane);
  renderSessionPane(lastInteractedPane, false);
}

function clearAllDrawings() {
  PANE_KEYS.forEach(k => {
    panes[k].drawings = [];
    panes[k].annotations = [];
    el('hud_' + k).style.display = 'none';
  });
  visiblePaneKeys().forEach(k => { saveCurrentCameraRange(k); renderSessionPane(k, false); });
}

function handleFileSelect(ev) {
  const file = ev.target.files[0];
  if (file) readCSVFileInBrowser(file);
}

function readCSVFileInBrowser(file) {
  el('datasetStatus').textContent = `Wczytywanie: ${file.name}...`;
  const reader = new FileReader();
  reader.onload = (e) => {
    const text = e.target.result;
    const lines = text.split(/\r?\n/);
    const parsed = [];

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i].trim();
      if (!line) continue;
      const c0 = line.charCodeAt(0);
      if (c0 < 48 || c0 > 57) continue;

      let parts;
      if (line.indexOf('\t') !== -1) parts = line.split('\t');
      else if (line.indexOf(';') !== -1) parts = line.split(';');
      else parts = line.split(',');
      if (parts.length < 5) continue;

      let dtRaw, o, h, l, c;
      if (parts[1].indexOf(':') !== -1 && parts.length >= 6) {
        dtRaw = parts[0].trim() + ' ' + parts[1].trim();
        o = parseFloat(parts[2]); h = parseFloat(parts[3]);
        l = parseFloat(parts[4]); c = parseFloat(parts[5]);
      } else {
        dtRaw = parts[0].trim();
        o = parseFloat(parts[1]); h = parseFloat(parts[2]);
        l = parseFloat(parts[3]); c = parseFloat(parts[4]);
      }
      if (isNaN(o) || isNaN(h) || isNaN(l) || isNaN(c)) continue;
      const tsMs = timeStrToTs(dtRaw);
      if (isNaN(tsMs)) continue;
      parsed.push([tsMs, o, h, l, c]);
    }

    if (parsed.length === 0) {
      alert("Nie rozpoznano świec w pliku CSV.");
      return;
    }

    rawBaseRows = parsed;
    el('datasetStatus').textContent = `${file.name} (${parsed.length.toLocaleString()} świec)`;
    buildDatasetFromRawRows();
    setTimeout(resizeVisibleCharts, 50);
  };
  reader.readAsText(file);
}

window.addEventListener('dragover', (e) => { e.preventDefault(); el('dropOverlay').style.display = 'flex'; });
window.addEventListener('dragleave', (e) => { if (e.relatedTarget === null) el('dropOverlay').style.display = 'none'; });
window.addEventListener('drop', (e) => {
  e.preventDefault();
  el('dropOverlay').style.display = 'none';
  if (e.dataTransfer.files && e.dataTransfer.files.length > 0) readCSVFileInBrowser(e.dataTransfer.files[0]);
});

document.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
  if (e.key === 'ArrowLeft' || e.key === 'a' || e.key === 'A') stepDay(-1);
  else if (e.key === 'ArrowRight' || e.key === 'd' || e.key === 'D') stepDay(1);
  else if (e.key === 'r' || e.key === 'R') resetAllSessions();
  else if (e.key === 's' || e.key === 'S') toggleSegAllMode();
  else if (e.key === 'Escape' || e.key === 'v' || e.key === 'V') setTool('pan');
  else if (e.key === 'm' || e.key === 'M') setTool('ruler');
  else if (e.key === 'b' || e.key === 'B') setTool('rect');
  else if (e.key === 'h' || e.key === 'H') setTool('hline');
  else if (e.key === 'i' || e.key === 'I') setTool('vline');
  else if (e.key === 'c' || e.key === 'C') toggleCrosshair();
  else if (e.key === '1' || e.key === '2' || e.key === '3') setLayout(e.key);
  else if ((e.ctrlKey || e.metaKey) && (e.key === 'z' || e.key === 'Z')) { e.preventDefault(); undoLastDrawing(); }
});

function hexToRgba(hex, alpha) {
  const clean = hex.replace('#', '');
  const r = parseInt(clean.substring(0, 2), 16) || 56;
  const g = parseInt(clean.substring(2, 4), 16) || 189;
  const b = parseInt(clean.substring(4, 6), 16) || 248;
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

// ===================== KLASYFIKACJA SESJI & DETEKCJA KONSOLIDACJI =====================
const CLS_COLORS = { UP: '#089981', DOWN: '#f23645', CONS: '#ffffff', VOL: '#22d3ee' };
const CLS_LABELS = { UP: 'WZROST', DOWN: 'SPADEK', CONS: 'KONSOLIDACJA', VOL: 'ZMIENNA' };
const CLS_RGBA   = { UP: '8, 153, 129', DOWN: '242, 54, 69', CONS: '255, 255, 255', VOL: '34, 211, 238' };
let refRangeCache = {};

function getTrendThr() {
  const v = parseFloat(el('trendThr').value);
  return (isFinite(v) && v > 0 && v < 1) ? v : 0.45;
}

function getRangeMult() {
  const v = parseFloat(el('rangeMult').value);
  return (isFinite(v) && v > 0) ? v : 0.40;
}

function getNetMult() {
  const v = parseFloat(el('netMult').value);
  return (isFinite(v) && v > 0) ? v : 0.50;
}

function getConsBoxMult() {
  const v = parseFloat(el('consBoxMult').value);
  return (isFinite(v) && v > 0) ? v : 0.32;
}

function getSegMoveMult() {
  const v = parseFloat(el('segMoveMult').value);
  return (isFinite(v) && v > 0) ? v : 0.16;
}

function getSegConsMin() {
  const v = parseFloat(el('segConsMin').value);
  return (isFinite(v) && v > 0) ? v : 25;
}

function getRefRange(role, win) {
  const key = role + '|' + win;
  if (refRangeCache[key] !== undefined) return refRangeCache[key];
  const ranges = [];
  for (let i = 0; i < tradingDays.length; i++) {
    const [s, e] = getSessionWindowTs(tradingDays[i], role, win);
    const sl = extractAndAggregateSession(s, e, '1M');
    if (sl.length < 10) continue;
    let hi = -Infinity, lo = Infinity;
    for (let j = 0; j < sl.length; j++) {
      if (sl[j].h > hi) hi = sl[j].h;
      if (sl[j].l < lo) lo = sl[j].l;
    }
    if (hi > lo) ranges.push(hi - lo);
  }
  ranges.sort((x, y) => x - y);
  const med = ranges.length >= 3 ? ranges[ranges.length >> 1] : null;
  refRangeCache[key] = med;
  return med;
}

function classifyBars(bars, role, win) {
  if (!bars || bars.length < 10) return null;
  const o = bars[0].o, c = bars[bars.length - 1].c;
  let hi = -Infinity, lo = Infinity, path = 0;
  for (let i = 0; i < bars.length; i++) {
    if (bars[i].h > hi) hi = bars[i].h;
    if (bars[i].l < lo) lo = bars[i].l;
    if (i > 0) path += Math.abs(bars[i].c - bars[i - 1].c);
  }
  const range = hi - lo;
  if (!(range > 0)) {
    return { cls: 'CONS', ratio: 0, net: 0, range: 0, rrel: 0, netrel: 0, excess: 0, upEx: 0, dnEx: 0, maxEx: 0, exrel: 0 };
  }

  const net = c - o;
  const absNet = Math.abs(net);
  const ratio = absNet / range;
  const er = path > 0 ? absNet / path : 0;
  const ref = getRefRange(role, win) || range;

  const bodyTop = Math.max(o, c);
  const bodyBot = Math.min(o, c);
  const upEx = Math.max(0, hi - bodyTop);
  const dnEx = Math.max(0, bodyBot - lo);
  const excess = upEx + dnEx;
  const maxEx = Math.max(upEx, dnEx);

  const rrel = range / ref;
  const netrel = absNet / ref;
  const exrel = excess / ref;
  const maxExRel = maxEx / ref;

  const maxAllowedExRel = getRangeMult();
  const isTrend = (ratio >= getTrendThr()) && (netrel >= getNetMult());
  const staysNearOpenClose =
    ((exrel <= maxAllowedExRel) && (maxExRel <= maxAllowedExRel * 0.78)) ||
    (rrel <= maxAllowedExRel * 1.35 && er <= 0.35);

  let cls;
  if (isTrend) {
    cls = net > 0 ? 'UP' : 'DOWN';
  } else if (staysNearOpenClose) {
    cls = 'CONS';
  } else {
    cls = 'VOL';
  }
  return { cls, ratio, net, range, rrel, netrel, excess, upEx, dnEx, maxEx, exrel };
}

// ===================== DETEKTOR KONSOLIDACJI BOCZNYCH (TURN-ALIGNED BOXES) =====================
// Przycina lewą i prawą krawędź okna [s, e], aby nie wciągać do konsolidacji końcówki poprzedniego impulsu ani początku wybicia
function trimConsolidationWindow(bars, s, e, boxHi, boxLo) {
  const n = bars.length;
  let i = s, j = e;

  // 1) Lewa krawędź: jeśli przed oknem cena wchodziła silnym ruchem spoza boxu, przesuń start do pierwszego punktu zwrotnego wewnątrz boxu
  if (i > 0) {
    const prevOutUp = bars[i - 1].c > boxHi || (i >= 2 && bars[i - 2].c > boxHi);
    const prevOutDn = bars[i - 1].c < boxLo || (i >= 2 && bars[i - 2].c < boxLo);
    if (prevOutDn) {
      // Cena weszła od dołu (rósł impuls wzrostowy) -> idź do pierwszego lokalnego szczytu
      while (i < j && bars[i + 1].c >= bars[i].c) i++;
    } else if (prevOutUp) {
      // Cena weszła od góry (spadał impuls spadkowy) -> idź do pierwszego lokalnego dołka
      while (i < j && bars[i + 1].c <= bars[i].c) i++;
    }
  }

  // 2) Prawa krawędź: jeśli tuż za oknem cena wybija poza box, cofnij koniec do ostatniego lokalnego dołka/szczytu przed wybiciem
  if (j < n - 1) {
    let lookHi = -Infinity, lookLo = Infinity;
    const lookEnd = Math.min(n - 1, j + 4);
    for (let k = j + 1; k <= lookEnd; k++) {
      if (bars[k].c > lookHi) lookHi = bars[k].c;
      if (bars[k].c < lookLo) lookLo = bars[k].c;
    }
    if (lookHi > boxHi) {
      // Wybicie górą -> cofnij do lokalnego minimum, z którego ruszyło wybicie
      while (j > i && bars[j].c >= bars[j - 1].c) j--;
      // Sprawdź, czy 1-2 świece wcześniej nie było jeszcze niższego punktu startowego
      for (let k = Math.max(i, j - 2); k < j; k++) {
        if (bars[k].c <= bars[j].c) j = k;
      }
    } else if (lookLo < boxLo) {
      // Wybicie dołem -> cofnij do lokalnego maksimum, z którego ruszył spadek
      while (j > i && bars[j].c <= bars[j - 1].c) j--;
      for (let k = Math.max(i, j - 2); k < j; k++) {
        if (bars[k].c >= bars[j].c) j = k;
      }
    }
  }

  return [i, j];
}

// Wyszukuje wszystkie kanały konsolidacji bocznej w sesji
function findConsolidationBoxes(bars, maxBoxHeight, minDurMs) {
  const n = bars.length;
  if (n < 3) return [];

  const candidates = [];

  for (let s = 0; s < n - 2; s++) {
    let hi = bars[s].c, lo = bars[s].c;
    let maxE = s;
    for (let e = s + 1; e < n; e++) {
      const c = bars[e].c;
      const nHi = c > hi ? c : hi;
      const nLo = c < lo ? c : lo;
      if (nHi - nLo > maxBoxHeight) break;
      hi = nHi;
      lo = nLo;
      maxE = e;
    }

    if (maxE <= s + 1) continue;
    if (bars[maxE].ts - bars[s].ts < minDurMs) continue;

    // Przytnij okno [s, maxE] do punktów zwrotnych na wejściu i wyjściu
    const [ts, te] = trimConsolidationWindow(bars, s, maxE, hi, lo);
    if (te <= ts + 1) continue;
    const durMs = bars[te].ts - bars[ts].ts;
    if (durMs < minDurMs) continue;

    let tHi = -Infinity, tLo = Infinity, path = 0, turns = 0, prevDir = 0;
    for (let k = ts; k <= te; k++) {
      const c = bars[k].c;
      if (c > tHi) tHi = c;
      if (c < tLo) tLo = c;
      if (k > ts) {
        const d = c - bars[k - 1].c;
        path += Math.abs(d);
        const sgn = d > 0.2 ? 1 : (d < -0.2 ? -1 : 0);
        if (sgn !== 0) {
          if (prevDir !== 0 && sgn !== prevDir) turns++;
          prevDir = sgn;
        }
      }
    }

    const boxSpan = tHi - tLo;
    const net = Math.abs(bars[te].c - bars[ts].c);
    const er = path > 0 ? net / path : 0;

    // Warunek bycia konsolidacją boczną (a nie jednostajnym ukośnym trendem):
    // - niska efektywność kierunkowa (ER <= 0.45) i co najmniej 1-2 zwroty wewnątrz kanału, LUB
    // - bardzo wąski kanał (boxSpan <= 0.60 * maxBoxHeight), LUB
    // - zmiana netto stanowi niewielką część wysokości kanału (net <= 0.62 * boxSpan)
    const isSideways =
      (er <= 0.46 && turns >= 1) ||
      (boxSpan <= maxBoxHeight * 0.60) ||
      (net <= boxSpan * 0.62 && turns >= 1);

    if (!isSideways) continue;

    // Punktacja: premiujemy dłuższe konsolidacje o niskim ER
    const score = (durMs / 60000) * (1.25 - 0.65 * er);
    candidates.push({ s: ts, e: te, score, hi: tHi, lo: tLo });
  }

  if (candidates.length === 0) return [];

  // Sortuj od najlepszych (najdłuższych i najbardziej płaskich)
  candidates.sort((a, b) => b.score - a.score);

  const chosen = [];
  for (let i = 0; i < candidates.length; i++) {
    const c = candidates[i];
    let overlaps = false;
    for (let j = 0; j < chosen.length; j++) {
      const ch = chosen[j];
      const ovStart = Math.max(c.s, ch.s);
      const ovEnd = Math.min(c.e, ch.e);
      if (ovEnd > ovStart) {
        overlaps = true;
        break;
      }
    }
    if (!overlaps) chosen.push(c);
  }

  chosen.sort((a, b) => a.s - b.s);

  // Scal sąsiednie konsolidacje, jeśli dzielą je tylko 1-2 świece i mieszczą się we wspólnym kanale
  const merged = [chosen[0]];
  for (let i = 1; i < chosen.length; i++) {
    const prev = merged[merged.length - 1];
    const cur = chosen[i];
    const combHi = Math.max(prev.hi, cur.hi);
    const combLo = Math.min(prev.lo, cur.lo);
    if (cur.s - prev.e <= 2 && (combHi - combLo) <= maxBoxHeight * 1.15) {
      prev.e = cur.e;
      prev.hi = combHi;
      prev.lo = combLo;
    } else {
      merged.push(cur);
    }
  }

  return merged;
}

// Dzieli lukę [s, e] pomiędzy konsolidacjami na impulsy WZROST (UP) i SPADEK (DOWN) za pomocą ZigZaga
function splitGapIntoImpulses(bars, s, e, minMove) {
  if (e <= s) return [];
  const pivots = [s];
  let dir = 0;
  let hiIdx = s, loIdx = s;
  let extIdx = s, extVal = bars[s].c;

  for (let i = s + 1; i <= e; i++) {
    const c = bars[i].c;
    if (dir === 0) {
      if (c > bars[hiIdx].c) hiIdx = i;
      if (c < bars[loIdx].c) loIdx = i;
      const upMove = bars[hiIdx].c - bars[s].c;
      const dnMove = bars[s].c - bars[loIdx].c;
      if (upMove >= minMove && bars[hiIdx].c - c >= minMove) {
        if (loIdx > s && bars[s].c - bars[loIdx].c >= minMove * 0.65 && loIdx < hiIdx) pivots.push(loIdx);
        pivots.push(hiIdx);
        dir = -1; extIdx = i; extVal = c;
      } else if (dnMove >= minMove && c - bars[loIdx].c >= minMove) {
        if (hiIdx > s && bars[hiIdx].c - bars[s].c >= minMove * 0.65 && hiIdx < loIdx) pivots.push(hiIdx);
        pivots.push(loIdx);
        dir = 1; extIdx = i; extVal = c;
      }
    } else if (dir === 1) {
      if (c >= extVal) {
        extVal = c; extIdx = i;
      } else if (extVal - c >= minMove) {
        pivots.push(extIdx);
        dir = -1; extIdx = i; extVal = c;
      }
    } else {
      if (c <= extVal) {
        extVal = c; extIdx = i;
      } else if (c - extVal >= minMove) {
        pivots.push(extIdx);
        dir = 1; extIdx = i; extVal = c;
      }
    }
  }

  if (dir !== 0 && extIdx > pivots[pivots.length - 1]) {
    pivots.push(extIdx);
  }
  if (pivots[pivots.length - 1] !== e) {
    // Jeśli ostatni mikro-odcinek od extIdx do e jest małym cofnięciem (< minMove), przypnij koniec prosto do e lub zostaw zwrot jeśli był duży
    if (pivots.length >= 2 && Math.abs(bars[e].c - bars[pivots[pivots.length - 1]].c) < minMove * 0.65) {
      pivots[pivots.length - 1] = e;
    } else {
      pivots.push(e);
    }
  }

  const out = [];
  for (let p = 0; p < pivots.length - 1; p++) {
    const a = pivots[p], b = pivots[p + 1];
    if (b <= a) continue;
    const net = bars[b].c - bars[a].c;
    if (Math.abs(net) < minMove * 0.55) {
      out.push({ s: a, e: b, cls: 'CONS' });
    } else {
      out.push({ s: a, e: b, cls: net >= 0 ? 'UP' : 'DOWN' });
    }
  }
  return out;
}

// Główna funkcja dzieląca sesję na sekwencję odcinków: KONSOLIDACJA (CONS), WZROST (UP), SPADEK (DOWN)
function segmentSessionBars(bars, role, win) {
  const n = bars ? bars.length : 0;
  if (n < 2) return [];

  let sHi = -Infinity, sLo = Infinity;
  for (let i = 0; i < n; i++) {
    if (bars[i].c > sHi) sHi = bars[i].c;
    if (bars[i].c < sLo) sLo = bars[i].c;
  }
  const sessSpan = Math.max(10, sHi - sLo);
  const ref = getRefRange(role, win) || sessSpan;
  const scale = Math.max(sessSpan * 0.85, ref * 0.75);

  const maxBoxHeight = Math.max(8, scale * getConsBoxMult());
  const minMove = Math.max(6, scale * getSegMoveMult());
  const consMinMs = getSegConsMin() * 60000;

  // Krok 1: Znajdź wszystkie wyraźne kanały konsolidacji bocznej
  const consBoxes = findConsolidationBoxes(bars, maxBoxHeight, consMinMs);

  // Krok 2: Wypełnij przestrzenie pomiędzy konsolidacjami impulsami WZROST / SPADEK
  const rawSegs = [];
  let cursor = 0;

  for (let i = 0; i < consBoxes.length; i++) {
    const cb = consBoxes[i];
    if (cb.s > cursor) {
      const gapSegs = splitGapIntoImpulses(bars, cursor, cb.s, minMove);
      for (let k = 0; k < gapSegs.length; k++) rawSegs.push(gapSegs[k]);
    }
    rawSegs.push({ s: cb.s, e: cb.e, cls: 'CONS' });
    cursor = cb.e;
  }

  if (cursor < n - 1) {
    const tailSegs = splitGapIntoImpulses(bars, cursor, n - 1, minMove);
    for (let k = 0; k < tailSegs.length; k++) rawSegs.push(tailSegs[k]);
  }

  if (rawSegs.length === 0) {
    return splitGapIntoImpulses(bars, 0, n - 1, minMove);
  }

  // Krok 3: Połącz sąsiednie odcinki tej samej klasy
  const merged = [rawSegs[0]];
  for (let i = 1; i < rawSegs.length; i++) {
    const prev = merged[merged.length - 1];
    const cur = rawSegs[i];
    if (cur.cls === prev.cls) {
      prev.e = cur.e;
    } else {
      merged.push({ s: cur.s, e: cur.e, cls: cur.cls });
    }
  }

  return merged;
}

function segmentNormalizedPath(path, stepMin, role, win) {
  const fakeBars = new Array(path.length);
  for (let i = 0; i < path.length; i++) {
    const v = path[i];
    fakeBars[i] = { ts: i * stepMin * 60000, o: v, h: v, l: v, c: v };
  }
  return segmentSessionBars(fakeBars, role, win);
}

// ===================== PANEL CZUŁOŚCI (suwaki) =====================
const SENS_DEFAULTS = { rangeMult: 0.40, netMult: 0.50, trendThr: 0.45, consBoxMult: 0.32, segConsMin: 25, segMoveMult: 0.16 };
let sensTimer = null;

function toggleSensPanel() {
  const p = el('sensPanel');
  p.classList.toggle('open');
  el('sensBtn').classList.toggle('active-tool', p.classList.contains('open'));
  if (p.classList.contains('open')) refreshSensPanel();
}

function onSensInput() {
  updateSensLabels();
  clearTimeout(sensTimer);
  sensTimer = setTimeout(() => { rerenderVisible(); refreshSensStats(); }, 120);
}

function resetSens() {
  Object.keys(SENS_DEFAULTS).forEach(k => { el(k).value = SENS_DEFAULTS[k]; });
  onSensInput();
}

function updateSensLabels() {
  el('val_rangeMult').textContent = `≤ ${getRangeMult().toFixed(2)} × typowy zakres`;
  el('val_netMult').textContent = `≥ ${getNetMult().toFixed(2)} × typowy zakres`;
  el('val_trendThr').textContent = `≥ ${Math.round(getTrendThr() * 100)}% zakresu`;
  el('val_consBoxMult').textContent = `≤ ${Math.round(getConsBoxMult() * 100)}% skali sesji`;
  el('val_segConsMin').textContent = `≥ ${Math.round(getSegConsMin())} min`;
  el('val_segMoveMult').textContent = `≥ ${Math.round(getSegMoveMult() * 100)}% skali sesji`;

  const ra = tradingDays.length ? getRefRange('ASIA', getWinVal('ASIA')) : null;
  const rl = tradingDays.length ? getRefRange('LONDON', getWinVal('LONDON')) : null;
  const f = (r, m, op) => r ? `${op} ${Math.round(r * m)} pkt` : '–';
  el('sensTyp').textContent = `Asia ${ra ? Math.round(ra) + ' pkt' : '–'}, London ${rl ? Math.round(rl) + ' pkt' : '–'}`;
  el('pts_rangeMult').textContent = `= Asia ${f(ra, getRangeMult(), '≤')}, London ${f(rl, getRangeMult(), '≤')}`;
  el('pts_netMult').textContent = `= Asia ${f(ra, getNetMult(), '≥')}, London ${f(rl, getNetMult(), '≥')}`;
  el('pts_consBoxMult').textContent = `= Asia ${f(ra, getConsBoxMult(), '≤')}, London ${f(rl, getConsBoxMult(), '≤')}`;
  el('pts_segMoveMult').textContent = `= Asia ${f(ra, getSegMoveMult(), '≥')}, London ${f(rl, getSegMoveMult(), '≥')}`;
}

function computeClassStats() {
  const out = {};
  ['ASIA', 'LONDON'].forEach(role => {
    const win = getWinVal(role);
    const c = { UP: 0, DOWN: 0, CONS: 0, VOL: 0, total: 0 };
    for (let i = 0; i < tradingDays.length; i++) {
      const [s, e] = getSessionWindowTs(tradingDays[i], role, win);
      const r = classifyBars(extractAndAggregateSession(s, e, '1M'), role, win);
      if (!r) continue;
      c[r.cls]++; c.total++;
    }
    out[role] = c;
  });
  return out;
}

function refreshSensStats() {
  if (!el('sensPanel').classList.contains('open') || tradingDays.length === 0) return;
  const st = computeClassStats();
  const cell = (c, k) => `<td style="color:${CLS_COLORS[k]}">${c[k]} (${c.total ? Math.round(c[k] / c.total * 100) : 0}%)</td>`;
  const row = (role) => `<tr><td><b>${role}</b> <span style="color:#64748b">(${st[role].total} dni)</span></td>${cell(st[role], 'UP')}${cell(st[role], 'DOWN')}${cell(st[role], 'CONS')}${cell(st[role], 'VOL')}</tr>`;
  el('sensStats').innerHTML =
    `<table class="sens-stats"><tr><th>Sesja</th><th>Wzrost</th><th>Spadek</th><th>Konsolid.</th><th>Zmienna</th></tr>${row('ASIA')}${row('LONDON')}</table>`;
}

function refreshSensPanel() { updateSensLabels(); refreshSensStats(); }

function rerenderVisible() {
  visiblePaneKeys().forEach(k => { saveCurrentCameraRange(k); renderSessionPane(k, false); });
}

function changeChartType(k, t) {
  const pane = panes[k];
  if (pane.ctype === t) return;
  if (pane.tf !== '1D') saveCurrentCameraRange(k);
  pane.ctype = t;
  Array.from(el('ct_' + k).querySelectorAll('.tf-btn')).forEach(btn => {
    btn.classList.toggle('active', btn.dataset.ct === t);
  });
  renderSessionPane(k, true);
}

// ===================== PDF Z NAKŁADKAMI (Asia x London + Opcja 3: Segmenty U/D/K) =====================
function sessionPath(bars, start, end, step) {
  const o = bars[0].o;
  const n = Math.floor((end - start) / 60000 / step);
  const y = new Array(n + 1);
  let j = 0, last = o;
  for (let g = 0; g <= n; g++) {
    const t = start + g * step * 60000;
    while (j < bars.length && bars[j].ts + 60000 <= t) { last = bars[j].c; j++; }
    y[g] = g === 0 ? 0 : +(last - o).toFixed(2);
  }
  return y;
}

function meanPath(paths) {
  const len = paths[0].length;
  const m = new Array(len);
  for (let g = 0; g < len; g++) {
    let sum = 0;
    for (let i = 0; i < paths.length; i++) sum += paths[i][g];
    m[g] = +(sum / paths.length).toFixed(2);
  }
  return m;
}

function buildOverlayFigure(items, role, cls, startTs, step, winLabel, winVal) {
  const n = items.length;
  const len = items[0].path.length;
  const todMs = ((startTs % 86400000) + 86400000) % 86400000;
  const baseTs = Date.UTC(2000, 0, 1) + todMs;
  const xs = [];
  for (let g = 0; g < len; g++) xs.push(tsToTimeStr(baseTs + g * step * 60000));

  const alpha = n <= 1 ? 0.92 : (n <= 8 ? 0.48 : (n <= 25 ? 0.30 : 0.18));
  const traces = [];

  if (ovSegMode) {
    ['UP', 'DOWN', 'CONS'].forEach(kCls => {
      const sx = [], sy = [];
      for (let i = 0; i < items.length; i++) {
        const p = items[i].path;
        const segs = items[i].segs || segmentNormalizedPath(p, step, role, winVal);
        for (let sIdx = 0; sIdx < segs.length; sIdx++) {
          const sg = segs[sIdx];
          if (sg.cls !== kCls) continue;
          for (let g = sg.s; g <= sg.e; g++) {
            sx.push(xs[g]);
            sy.push(p[g]);
          }
          sx.push(null);
          sy.push(null);
        }
      }
      if (sx.length > 0) {
        traces.push({
          x: sx, y: sy, type: 'scatter', mode: 'lines',
          line: { color: `rgba(${CLS_RGBA[kCls]}, ${alpha})`, width: kCls === 'CONS' ? 1.6 : 1.35 },
          hoverinfo: 'skip', showlegend: false
        });
      }
    });
  } else {
    const rgb = CLS_RGBA[cls];
    items.forEach(it => {
      traces.push({
        x: xs, y: it.path, type: 'scatter', mode: 'lines',
        line: { color: `rgba(${rgb}, ${alpha})`, width: 1.2 }, hoverinfo: 'skip', showlegend: false
      });
    });
  }

  if (n > 1) {
    traces.push({
      x: xs, y: meanPath(items.map(i => i.path)), type: 'scatter', mode: 'lines',
      line: { color: '#fbbf24', width: 3.5 }, hoverinfo: 'skip', showlegend: false
    });
  }

  const spanMs = (len - 1) * step * 60000;
  const tickH = spanMs > 10 * 3600000 ? 2 : 1;
  const tickvals = [], ticktext = [];
  for (let t = baseTs; t <= baseTs + spanMs; t += tickH * 3600000) {
    const s = tsToTimeStr(t);
    tickvals.push(s);
    ticktext.push(s.slice(11, 16));
  }

  const subModeTxt = ovSegMode ? '  |  odcinki: Zielony=Wzrost, Czerwony=Spadek, Biały=Kons.' : '';
  const layout = {
    paper_bgcolor: '#0c101a', plot_bgcolor: '#0c101a',
    margin: { l: 10, r: 80, t: 52, b: 40 }, showlegend: false,
    title: {
      text: `<b>${role} ${winLabel} — ${CLS_LABELS[cls]}</b>  |  n = ${n}${n > 1 ? '  |  żółta = średnia' : ''}${subModeTxt}`,
      x: 0.01, xanchor: 'left', font: { size: 13.5, color: '#e2e8f0' }
    },
    xaxis: {
      type: 'date', range: [xs[0], xs[len - 1]], tickmode: 'array', tickvals, ticktext,
      gridcolor: '#171e2e', linecolor: '#2a344a', tickfont: { size: 12, color: '#e2e8f0' }
    },
    yaxis: {
      side: 'right', gridcolor: '#171e2e', linecolor: '#2a344a',
      zeroline: true, zerolinecolor: '#64748b', zerolinewidth: 1.5,
      tickfont: { size: 12, color: '#cbd5e1' },
      title: { text: 'pkt od Open sesji', font: { size: 11, color: '#94a3b8' } }
    }
  };
  return { data: traces, layout };
}

async function exportOverlayPdf() {
  if (!window.jspdf) { alert('Biblioteka jsPDF się nie wczytała (sprawdź internet).'); return; }
  if (tradingDays.length === 0) { alert('Brak danych.'); return; }

  const btn = el('ovBtn');
  btn.disabled = true;
  try {
    const STEP = 5;
    const nDays = Math.max(5, Math.min(tradingDays.length, parseInt(el('ovDays').value, 10) || 90));
    const startIdx = tradingDays.length - nDays;
    const asiaWin = getWinVal('ASIA');
    const lonWin = getWinVal('LONDON');
    const thr = getTrendThr();
    const fmtH = h => pad2(Math.floor(h)) + ':' + (h % 1 ? '30' : '00');
    const winLabelOf = (role, w) => { const [a, b] = String(w).split('_').map(Number); return fmtH(a) + (role === 'ASIA' && a >= 12 ? ' (D-1)' : '') + ' – ' + fmtH(b); };
    const asiaLabel = winLabelOf('ASIA', asiaWin);
    const lonLabel = winLabelOf('LONDON', lonWin);

    const days = [];
    for (let i = startIdx; i < tradingDays.length; i++) {
      const d = tradingDays[i];
      const [as, ae] = getSessionWindowTs(d, 'ASIA', asiaWin);
      const [ls, le] = getSessionWindowTs(d, 'LONDON', lonWin);
      const aBars = extractAndAggregateSession(as, ae, '1M');
      const lBars = extractAndAggregateSession(ls, le, '1M');
      const ac = classifyBars(aBars, 'ASIA', asiaWin), lc = classifyBars(lBars, 'LONDON', lonWin);
      if (!ac || !lc) continue;
      const aPath = sessionPath(aBars, as, ae, STEP);
      const lPath = sessionPath(lBars, ls, le, STEP);
      days.push({
        d,
        a: { cls: ac.cls, start: as, path: aPath, segs: segmentNormalizedPath(aPath, STEP, 'ASIA', asiaWin) },
        l: { cls: lc.cls, start: ls, path: lPath, segs: segmentNormalizedPath(lPath, STEP, 'LONDON', lonWin) }
      });
    }
    if (days.length === 0) { alert('Brak dni z kompletnymi sesjami Asia i London.'); return; }

    const ORDER = ['DOWN', 'UP', 'CONS', 'VOL'];
    const cases = [];
    ORDER.forEach(a => ORDER.forEach(l => {
      cases.push({ a, l, list: days.filter(x => x.a.cls === a && x.l.cls === l) });
    }));

    const { jsPDF } = window.jspdf;
    const doc = new jsPDF({ orientation: 'landscape', unit: 'mm', format: 'a4' });
    const pageW = 297, margin = 8;

    doc.setFont('helvetica', 'bold');
    doc.setFontSize(16);
    doc.text('Asia x London - nakladki sesji (UTC-4)', 14, 16);
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(9);
    doc.text(`Dni: ${days[0].d} -> ${days[days.length - 1].d} (${days.length} dni z kompletem danych)  |  Asia ${asiaLabel}  |  London ${lonLabel}`, 14, 23);
    doc.text(`TREND: |Close-Open|/(High-Low) >= ${thr.toFixed(2)} i |Close-Open| >= ${getNetMult().toFixed(2)} x typowy zakres sesji`, 14, 28);
    doc.text(`KONSOLIDACJA WEWN.: maks. kanal ${(getConsBoxMult()*100).toFixed(0)}% skali, min. czas ${getSegConsMin()} min, min. impuls ${(getSegMoveMult()*100).toFixed(0)}% skali`, 14, 33);
    doc.text(`Tryb kolorowania sciezek: ${ovSegMode ? 'SEGMENTY (Zielony = Wzrost, Czerwony = Spadek, Bialy = Konsolidacja)' : '1 kolor na cala sesje'}. Zolta linia = srednia z dni.`, 14, 38);

    const x0 = 14, labelW = 46, cellW = 55, cellH = 16, y0 = 52;
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(10);
    doc.text('Asia \\ London', x0 + 2, y0 - 3);
    ORDER.forEach((l, ci) => {
      doc.rect(x0 + labelW + ci * cellW, y0 - 8, cellW, 8);
      doc.text('London: ' + CLS_LABELS[l], x0 + labelW + ci * cellW + 2, y0 - 2.5);
    });
    ORDER.forEach((a, ri) => {
      const y = y0 + ri * cellH;
      doc.rect(x0, y, labelW, cellH);
      doc.text('Asia: ' + CLS_LABELS[a], x0 + 2, y + cellH / 2 + 1.5);
      ORDER.forEach((l, ci) => {
        const c = cases.find(cc => cc.a === a && cc.l === l);
        doc.rect(x0 + labelW + ci * cellW, y, cellW, cellH);
        doc.setFont('helvetica', 'normal');
        doc.text(`${c.list.length} dni  (${(c.list.length / days.length * 100).toFixed(0)}%)`, x0 + labelW + ci * cellW + 2, y + cellH / 2 + 1.5);
        doc.setFont('helvetica', 'bold');
      });
    });

    const nonEmpty = cases.filter(c => c.list.length > 0);
    const colW = (pageW - 2 * margin - 4) / 2;
    const imgW = 1100, imgH = 860;
    const chartH = colW * (imgH / imgW);

    for (let ci = 0; ci < nonEmpty.length; ci++) {
      const c = nonEmpty[ci];
      btn.textContent = `⏳ ${ci + 1}/${nonEmpty.length}`;
      await new Promise(r => setTimeout(r, 10));

      const figA = buildOverlayFigure(c.list.map(x => ({ path: x.a.path, segs: x.a.segs })), 'ASIA', c.a, c.list[0].a.start, STEP, asiaLabel, asiaWin);
      const figL = buildOverlayFigure(c.list.map(x => ({ path: x.l.path, segs: x.l.segs })), 'LONDON', c.l, c.list[0].l.start, STEP, lonLabel, lonWin);
      const imgA = await Plotly.toImage(figA, { format: 'png', width: imgW, height: imgH, scale: 1.5 });
      const imgL = await Plotly.toImage(figL, { format: 'png', width: imgW, height: imgH, scale: 1.5 });

      doc.addPage();
      doc.setFont('helvetica', 'bold');
      doc.setFontSize(13);
      doc.text(`ASIA: ${CLS_LABELS[c.a]}  +  LONDON: ${CLS_LABELS[c.l]}   (${c.list.length} z ${days.length} dni, ${(c.list.length / days.length * 100).toFixed(0)}%)`, margin, 12);
      doc.setFont('helvetica', 'normal');
      doc.setFontSize(8);
      const dateLines = doc.splitTextToSize('Dni: ' + c.list.map(x => x.d).join(', '), pageW - 2 * margin);
      doc.text(dateLines.slice(0, 4), margin, 18);
      const yImg = 18 + Math.min(4, dateLines.length) * 3.6 + 3;
      doc.addImage(imgA, 'PNG', margin, yImg, colW, chartH, undefined, 'FAST');
      doc.addImage(imgL, 'PNG', margin + colW + 4, yImg, colW, chartH, undefined, 'FAST');
    }

    doc.save(`asia_london_nakladki_${days[0].d}_${days[days.length - 1].d}.pdf`);
  } catch (err) {
    console.error(err);
    alert('Błąd eksportu PDF z nakładkami: ' + err);
  } finally {
    btn.disabled = false;
    btn.textContent = '🧩 PDF Nakładki';
  }
}

// ===================== EKSPORT PDF (Asia + London, ostatnie N dni) =====================
async function exportPdf() {
  if (!window.jspdf) { alert('Biblioteka jsPDF się nie wczytała (sprawdź internet).'); return; }
  if (tradingDays.length === 0) { alert('Brak danych.'); return; }

  const nDays = Math.max(1, Math.min(tradingDays.length, parseInt(el('pdfDays').value, 10) || 30));
  const btn = el('pdfBtn');
  btn.disabled = true;

  const saved = { idx: currentDayIdx, layout: layoutMode, drawings: {}, ann: {} };
  PANE_KEYS.forEach(k => {
    saved.drawings[k] = panes[k].drawings;
    saved.ann[k] = panes[k].annotations;
    panes[k].drawings = [];
    panes[k].annotations = [];
  });

  try {
    setLayout(2);
    await new Promise(r => setTimeout(r, 150));

    const { jsPDF } = window.jspdf;
    const doc = new jsPDF({ orientation: 'portrait', unit: 'mm', format: 'a4' });
    const pageW = 210, pageH = 297, margin = 8, gap = 3;
    const colW = (pageW - 2 * margin - gap) / 2;
    const chartH = colW * 0.6;
    const rowH = 6 + chartH + 4;
    const perPage = Math.max(1, Math.floor((pageH - 2 * margin) / rowH));
    const weekdays = ['Niedz', 'Pon', 'Wt', 'Sr', 'Czw', 'Pt', 'Sob'];
    const startIdx = tradingDays.length - nDays;

    for (let n = 0; n < nDays; n++) {
      const dayIdx = startIdx + n;
      const dateStr = tradingDays[dayIdx];
      btn.textContent = `⏳ ${n + 1}/${nDays}`;

      await loadDaySessions(dayIdx, true);
      await new Promise(r => setTimeout(r, 30));

      const imgs = await Promise.all(['p0', 'p1'].map(k =>
        Plotly.toImage(el('chart_' + k), { format: 'png', width: 940, height: 564, scale: 1.5 })
      ));

      const slot = n % perPage;
      if (slot === 0 && n > 0) doc.addPage();
      const y = margin + slot * rowH;

      const wd = weekdays[new Date(timeStrToTs(dateStr + ' 00:00:00')).getUTCDay()];
      const a = panes.p0, l = panes.p1;
      const title = `${dateStr} (${wd})  |  ASIA ${tsToTimeStr(a.sessionStartTs).slice(5, 16)} -> ${tsToTimeStr(a.sessionEndTs).slice(5, 16)}  |  LONDON ${tsToTimeStr(l.sessionStartTs).slice(5, 16)} -> ${tsToTimeStr(l.sessionEndTs).slice(5, 16)}  (UTC-4)`;
      doc.setFont('helvetica', 'bold');
      doc.setFontSize(8.5);
      doc.text(title, margin, y + 3.5);
      doc.addImage(imgs[0], 'PNG', margin, y + 5, colW, chartH, undefined, 'FAST');
      doc.addImage(imgs[1], 'PNG', margin + colW + gap, y + 5, colW, chartH, undefined, 'FAST');
    }

    doc.save(`asia_london_${tradingDays[startIdx]}_${tradingDays[tradingDays.length - 1]}.pdf`);
  } catch (err) {
    console.error(err);
    alert('Błąd eksportu PDF: ' + err);
  } finally {
    PANE_KEYS.forEach(k => { panes[k].drawings = saved.drawings[k]; panes[k].annotations = saved.ann[k]; });
    btn.disabled = false;
    btn.textContent = '📄 PDF';
    setLayout(saved.layout);
    loadDaySessions(saved.idx, true);
  }
}

function initApp() {
  buildPaneCards();

  if (embeddedRows && embeddedRows.length > 0) {
    rawBaseRows = embeddedRows;
  } else {
    const demoDays = ['2026-10-12', '2026-10-13', '2026-10-14', '2026-10-15', '2026-10-16'];
    let price = 20250.0, seed = 101;
    function rand() { seed = (seed * 1664525 + 1013904223) % 4294967296; return (seed / 4294967296) - 0.5; }
    const generated = [];
    for (const dStr of demoDays) {
      const baseTs = timeStrToTs(dStr + ' 00:00:00');
      for (let m = 0; m < 1440; m++) {
        const ts = baseTs + m * 60000;
        const hr = Math.floor(m / 60);
        let vol = 3.5;
        if (hr >= 2 && hr <= 8) vol = 8.5;
        if (hr >= 9 && hr <= 16) vol = 14.0;
        const delta = rand() * vol;
        const o = price, c = price + delta;
        const h = Math.max(o, c) + Math.abs(rand()) * (vol * 0.6);
        const l = Math.min(o, c) - Math.abs(rand()) * (vol * 0.6);
        price = c;
        generated.push([ts, +o.toFixed(2), +h.toFixed(2), +l.toFixed(2), +c.toFixed(2)]);
      }
    }
    rawBaseRows = generated;
  }
  buildDatasetFromRawRows();
}

initApp();
</script>
</body>
</html>"""

    html_out = (
        html_template
        .replace("__SOURCE_NAME__", source_name)
        .replace("__EMBEDDED_ROWS_JSON__", json.dumps(rows))
    )

    out_path = os.path.join(os.getcwd(), "asia_london_inspector.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html_out)

    print(f"[3/3] Gotowe! Zapisano plik: {out_path}")
    try:
        webbrowser.open(f"file://{os.path.abspath(out_path)}")
    except Exception:
        pass


if __name__ == "__main__":
    build_asia_london_inspector()