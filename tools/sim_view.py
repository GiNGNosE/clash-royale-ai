"""模擬戦 (crbot/arena_sim.py) を、ブラウザで再生できる 1 枚の HTML にする。

    PYTHONPATH=. .venv/bin/python -m tools.sim_view scenarios/05_mini_pekka_vs_knight_lure.json -o sim_view/lure.html
    PYTHONPATH=. .venv/bin/python -m tools.sim_view                    # scenarios/ の全部 → sim_view/index.html

シナリオを複数渡すと、1 枚のページの中で切り替えられる。できた HTML はそれだけで動く
(外部のファイルやネットは要らない)。ダブルクリックでブラウザに開けばよい。
"""
import argparse
import json
import sys
from pathlib import Path

from crbot import arena_sim

ROOT = Path(__file__).parent.parent

# ユニット名 → (画面に出す短い名前, 正式な名前)
NAMES = {
    "knight": ("ナイト", "ナイト"), "goblin_gang": ("ギャング", "ゴブリンギャング"), "barbarian_barrel": ("ババ樽", "バーバリアンバレル"), "archer": ("アチャ", "アーチャー"), "archers": ("アチャ", "アーチャー"),
    "goblin": ("ゴブ", "ゴブリン"), "goblins": ("ゴブ", "ゴブリン"),
    "spear_goblin": ("槍ゴブ", "槍ゴブリン"), "spear_goblins": ("槍ゴブ", "槍ゴブリン"),
    "giant": ("ジャイ", "ジャイアント"), "pekka": ("ペッカ", "P.E.K.K.A"),
    "minion": ("ガゴ", "ガーゴイル"), "minions": ("ガゴ", "ガーゴイル"), "minion_horde": ("ガゴ群", "ガーゴイルの群れ"),
    "witch": ("ネクロ", "ネクロマンサー"), "barbarian": ("ババ", "バーバリアン"), "barbarians": ("ババ", "バーバリアン"),
    "royal_recruit": ("親衛", "ロイヤル親衛隊"), "royal_recruits": ("親衛", "ロイヤル親衛隊"), "guard": ("ガード", "ガード"), "guards": ("ガード", "ガード"),
    "unknown": ("不明", "見分けられない敵"), "own_unit": ("味方", "自分のユニット (表示が出ているもの。種類は読んでいない)"),
    "elite_barbarian": ("エリババ", "エリートバーバリアン"), "elite_barbarians": ("エリババ", "エリートバーバリアン"),
    "skeleton": ("スケ", "スケルトン"), "skeletons": ("スケ", "スケルトン"), "skeleton_army": ("スケ群", "スケルトン部隊"),
    "valkyrie": ("バルキ", "バルキリー"), "bomber": ("ボンバ", "ボンバー"), "musketeer": ("マスケ", "マスケット銃士"),
    "baby_dragon": ("ベビド", "ベビードラゴン"), "wizard": ("ウィズ", "ウィザード"),
    "mini_pekka": ("ミニペ", "ミニ P.E.K.K.A"), "hog_rider": ("ホグ", "ホグライダー"),
    "battle_ram": ("ラム", "攻城バーバリアン"), "mega_minion": ("メガゴ", "メガガーゴイル"),
    "bat": ("コウモ", "コウモリ"), "bats": ("コウモ", "コウモリの群れ"),
    "skeleton_dragon": ("スケド", "スケルトンドラゴン"), "skeleton_dragons": ("スケド", "スケルトンドラゴン"),
    "goblin_giant": ("ゴブジャ", "ゴブリンジャイアント"), "electro_spirit": ("エレスピ", "エレクトロスピリット"),
    "fire_spirit": ("ファイスピ", "ファイアスピリット"), "ice_spirit": ("アイスピ", "アイススピリット"),
    "ice_golem": ("アイゴレ", "アイスゴーレム"), "golem": ("ゴレ", "ゴーレム"), "Golemite": ("ミニゴレ", "ミニゴーレム"),
    "royal_giant": ("ロイジャ", "ロイヤルジャイアント"), "balloon": ("風船", "エアバルーン"),
    "goblin_brute": ("ブルート", "ゴブリンブルート"),
    "tombstone": ("墓石", "墓石"), "cannon": ("大砲", "大砲"), "bomb_tower": ("ボムタ", "ボムタワー"),
    "inferno_tower": ("インフェ", "インフェルノタワー"), "goblin_cage": ("檻", "ゴブリンの檻"),
    "goblin_hut": ("小屋", "ゴブリンの小屋"), "tesla": ("テスラ", "テスラ"), "barbarian_hut": ("バ小屋", "バーバリアンの小屋"),
    "own_left": ("左", "自分の左タワー"), "own_right": ("右", "自分の右タワー"), "own_king": ("キング", "自分のキングタワー"),
    "enemy_left": ("左", "敵の左タワー"), "enemy_right": ("右", "敵の右タワー"), "enemy_king": ("キング", "敵のキングタワー"),
}


def _opponent(name):
    """opponents/<場面名>.png (相手の名前の画像) があれば、ページに埋め込める形で返す。"""
    import base64
    p = Path("opponents") / f"{name}.png"
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode() if p.exists() else None


def record(path):
    """シナリオのファイルを模擬戦にかけて、再生用のデータにする。"""
    return record_scene(arena_sim.load_scenario(path), Path(path).stem)


def record_scene(sc, name, opponent=None):
    """シナリオ (辞書) を模擬戦にかけて、再生用のデータにする。opponent は相手の名前の画像 (data URI)。"""
    r = arena_sim.simulate(sc, record=True)
    return {
        "id": name, "title": sc.get("title", name), "note": sc.get("note", ""), "opponent": opponent or _opponent(name),
        "duration": r["time"], "king_level": sc.get("king_level", 9),
        "frames": r["frames"], "events": r["events"], "meta": r["meta"],
        "towers": r["towers"], "tower_damage": r["tower_damage"], "units": r["units"],
    }


def render(scenarios):
    from crbot import belief_new as belief
    data = {"scenarios": scenarios, "names": NAMES, "kinds": sorted(belief.TYPES, key=lambda k: NAMES.get(k, (0, k))[1]), "cols": arena_sim.COLS, "rows": arena_sim.ROWS,
            "river": [arena_sim.RIVER_TOP, arena_sim.RIVER_BOTTOM], "bridges": list(arena_sim.BRIDGE_X),
            "bridge_half": arena_sim.BRIDGE_HALF}
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return PAGE.replace("__DATA__", blob)


def main(argv=None):
    ap = argparse.ArgumentParser(description="模擬戦を再生する HTML を作る")
    ap.add_argument("scenarios", nargs="*", help="シナリオの JSON (省くと scenarios/ の全部)")
    ap.add_argument("-o", "--out", help="出力する HTML (省くと sim_view/<名前>.html、複数なら sim_view/index.html)")
    args = ap.parse_args(argv)
    paths = [Path(p) for p in args.scenarios] or sorted((ROOT / "scenarios").glob("*.json"))
    if not paths:
        sys.exit("シナリオがありません")
    out = Path(args.out) if args.out else ROOT / "sim_view" / (f"{paths[0].stem}.html" if len(paths) == 1 else "index.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    scenarios = [record(p) for p in paths]
    out.write_text(render(scenarios), encoding="utf-8")
    print(f"wrote {out} ({len(scenarios)} シナリオ, {out.stat().st_size // 1024} KB)")


PAGE = r"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>模擬戦ビューア</title>
<style>
  :root { --bg:#f4f1ea; --panel:#fffdf8; --ink:#22262b; --sub:#6a6f76; --line:#d9d3c4; --own:#2f6fde; --enemy:#d8433b; --accent:#1f7a5c; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--ink); font:14px/1.6 -apple-system,"Hiragino Sans","Yu Gothic UI","Noto Sans JP",sans-serif; }
  .wrap { display:flex; flex-wrap:wrap; gap:16px; padding:16px; max-width:1180px; margin:0 auto; align-items:flex-start; }
  .stage { flex:0 0 auto; }
  canvas { display:block; background:#7fb069; border-radius:8px; max-width:100%; touch-action:none; cursor:crosshair; }
  .side { flex:1 1 380px; min-width:300px; display:flex; flex-direction:column; gap:12px; }
  .card { background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:12px 14px; }
  h1 { font-size:17px; margin:0 0 6px; }
  h2 { font-size:13px; margin:0 0 6px; color:var(--sub); font-weight:600; }
  select { width:100%; font:inherit; padding:6px 8px; border:1px solid var(--line); border-radius:6px; background:#fff; color:var(--ink); }
  .note { color:var(--sub); margin:8px 0 0; }
  .controls { display:flex; flex-wrap:wrap; gap:6px; align-items:center; }
  button { font:inherit; padding:6px 12px; border:1px solid var(--line); border-radius:6px; background:#fff; color:var(--ink); cursor:pointer; }
  button:hover { border-color:var(--accent); }
  button.on { background:var(--accent); border-color:var(--accent); color:#fff; }
  #play { min-width:92px; font-weight:600; }
  input[type=range] { width:100%; margin:10px 0 2px; accent-color:var(--accent); }
  .time { font-variant-numeric:tabular-nums; color:var(--sub); }
  label.chk { display:flex; gap:6px; align-items:center; margin-top:6px; cursor:pointer; }
  table { border-collapse:collapse; width:100%; font-variant-numeric:tabular-nums; }
  td, th { padding:2px 6px; text-align:right; border-bottom:1px solid var(--line); }
  td:first-child, th:first-child { text-align:left; }
  th { color:var(--sub); font-weight:600; font-size:12px; }
  .own { color:var(--own); } .enemy { color:var(--enemy); }
  #log { height:320px; overflow:auto; font-size:13px; font-variant-numeric:tabular-nums; }
  #log div { padding:1px 0; border-bottom:1px dotted var(--line); }
  #log .t { color:var(--sub); display:inline-block; width:4.2em; }
  #log .marks { display:block; margin:0 0 4px 4.2em; }
  #log .marks select { font-size:11px; max-width:22em; }
  #log .marks button { font-size:11px; padding:1px 6px; margin-right:4px; border:1px solid var(--line); background:var(--panel); border-radius:10px; cursor:pointer; color:var(--sub); }
  #log .marks button.on { color:#fff; border-color:transparent; }
  #log .marks button.on.good { background:var(--accent); }
  #log .marks button.on.bad { background:var(--enemy); }
  #log .why { display:block; margin:1px 0 3px 4.2em; color:var(--sub); font-size:12px; line-height:1.45; }
  #info { min-height:3.2em; }
  .legend { color:var(--sub); font-size:12px; margin:0; }
  .hand { display:flex; gap:4px; align-items:center; min-height:30px; padding:3px 0; font-size:12px; flex-wrap:nowrap; }
  .hand[hidden] { display:none; }
  .hand .who { color:var(--sub); width:3.2em; flex:0 0 auto; }
  .hand .cardchip { border:1px solid var(--line); border-radius:6px; padding:2px 6px; background:var(--panel); white-space:nowrap; }
  .hand .cardchip.e { border-color:var(--enemy); } .hand .cardchip.o { border-color:var(--own); }
  .hand .cardchip.off { opacity:.45; }
  .hand .elixir { background:#c93ad6; color:#fff; font-weight:800; border-radius:50% 50% 50% 50% / 60% 60% 40% 40%; min-width:24px; height:24px; display:inline-flex; align-items:center; justify-content:center; padding:0 5px; white-space:nowrap; }
  .hand .elixir small { font-size:8px; font-weight:600; margin-left:2px; opacity:.9; }
  .hand .next { font-size:10px; color:var(--sub); padding:1px 4px; border:1px dashed var(--line); border-radius:5px; white-space:nowrap; }
</style>
</head>
<body>
<div class="wrap">
  <div class="stage"><div class="hand" id="handE"></div><canvas id="cv"></canvas><div class="hand" id="handO"></div></div>
  <div class="side">
    <div class="card">
      <h1>模擬戦ビューア</h1>
      <select id="pick" aria-label="シナリオ"></select>
      <p class="note" id="note"></p>
      <p class="note" id="oppline" hidden>相手: <img id="opp" alt="相手の名前" style="height:28px;vertical-align:middle;border-radius:4px"></p>
    </div>
    <div class="card">
      <div class="controls">
        <button id="play">▶ 再生</button>
        <button id="restart">最初から</button>
        <span style="flex:1"></span>
        <span>速さ</span>
        <button class="spd" data-s="0.5">x0.5</button>
        <button class="spd on" data-s="1">x1</button>
        <button class="spd" data-s="2">x2</button>
        <button class="spd" data-s="4">x4</button>
      </div>
      <input type="range" id="seek" min="0" max="1" step="0.05" value="0" aria-label="時刻">
      <div class="time"><span id="now">0.0</span> 秒 / <span id="end">0.0</span> 秒<span id="clock" style="margin-left:12px;font-weight:700"></span></div>
      <label class="chk"><input type="checkbox" id="all"> 全員の射程 (実線) と視界 (点線) を表示</label>
      <label class="chk"><input type="checkbox" id="grid" checked> マス目と番号を表示</label>
    </div>
    <div class="card">
      <h2>選んだユニット (アリーナの上でクリック、またはカーソルを乗せる)</h2>
      <div id="info">—</div>
    </div>
    <div class="card">
      <h2>タワー</h2>
      <table id="towers"></table>
    </div>
    <div class="card">
      <h2>出来事</h2>
      <div id="log"></div>
      <p class="legend">自分の手に評価を付けると、下の欄に出ます。まとめてコピーして Claude に渡すと、判断の重みに反映されます。</p>
      <textarea id="marks" readonly rows="3" style="width:100%;font:12px ui-monospace,monospace;"></textarea>
      <button onclick="navigator.clipboard.writeText($('marks').value)">評価をコピー</button>
    </div>
    <div class="card">
      <p class="legend">青 = 自分、赤 = 敵。丸 = ユニット、二重の輪 = 飛んでいるユニット、四角 = 建物とタワー。
      薄い色 = 出現中 (まだ動けない)。細い線 = 今狙っている相手、太い線 = 攻撃した瞬間。
      実線の円 = 射程、点線の円 = 視界 (敵に気付く距離)。上が敵陣、下が自陣。番号は列 (横) と行 (縦)。
      キー: スペース = 再生 / 停止、← → = 0.5 秒ずつ動かす。</p>
    </div>
  </div>
</div>
<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
const DATA = JSON.parse(document.getElementById("data").textContent);
const COLS = DATA.cols, ROWS = DATA.rows;
const cv = document.getElementById("cv"), ctx = cv.getContext("2d");
const PAD = 18;                       // 番号を書く余白
let S = 22;                           // 1 マスの大きさ (px)
let sc = null, t = 0, playing = false, speed = 1, selected = null, hover = null, lastTick = 0, logCount = -1;
const $ = id => document.getElementById(id);
const OWN = "#2f6fde", ENEMY = "#d8433b";

function shortName(n) { return (DATA.names[n] || [n, n])[0]; }
function fullName(n) { return (DATA.names[n] || [n, n])[1]; }
function sideName(s) { return s === "own" ? "自分" : "敵"; }

function resize() {
  const availW = Math.min(window.innerWidth - 32, 560), availH = Math.max(window.innerHeight - 40, 420);
  S = Math.max(12, Math.floor(Math.min((availW - PAD) / COLS, (availH - PAD) / ROWS)));
  const w = COLS * S + PAD, h = ROWS * S + PAD, dpr = window.devicePixelRatio || 1;
  cv.style.width = w + "px"; cv.style.height = h + "px";
  cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  draw();
}
const X = c => PAD + c * S, Y = r => PAD + r * S;

function load(i) {
  sc = DATA.scenarios[i];
  sc.maps = new Array(sc.frames.length);
  sc.shownHand = null;
  t = 0; playing = false; selected = null; hover = null; logCount = -1;
  $("note").textContent = sc.note;
  $("oppline").hidden = !sc.opponent; if (sc.opponent) $("opp").src = sc.opponent;
  $("seek").max = sc.duration; $("seek").value = 0;
  $("end").textContent = sc.duration.toFixed(1);
  $("log").innerHTML = "";
  syncPlay(); draw();
}

function frameIndex(time) {
  const f = sc.frames; let lo = 0, hi = f.length - 1;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (f[mid].t <= time + 1e-6) lo = mid; else hi = mid - 1; }
  return lo;
}
function mapOf(i) {
  if (!sc.maps[i]) { const m = new Map(); for (const e of sc.frames[i].u) m.set(e[0], e); sc.maps[i] = m; }
  return sc.maps[i];
}
// 今の時刻の全員の様子 (前後のコマの間をなめらかにつなぐ)
function snapshot() {
  const i = frameIndex(t), a = sc.frames[i], j = Math.min(i + 1, sc.frames.length - 1), b = sc.frames[j];
  const k = b.t > a.t ? Math.min(1, Math.max(0, (t - a.t) / (b.t - a.t))) : 0;
  const mb = mapOf(j), units = [], pos = new Map();
  for (const e of a.u) {
    const o = mb.get(e[0]), m = sc.meta[e[0]];
    const u = { id: e[0], x: o ? e[1] + (o[1] - e[1]) * k : e[1], y: o ? e[2] + (o[2] - e[2]) * k : e[2],
                hp: e[3], target: e[4], state: e[5], m: m };
    units.push(u); pos.set(u.id, u);
  }
  return { units, pos, shots: k > 0 ? b.s : [], k };
}

function drawField() {
  const w = COLS * S, h = ROWS * S;
  ctx.clearRect(0, 0, cv.width, cv.height);
  ctx.fillStyle = "#f4f1ea"; ctx.fillRect(0, 0, w + PAD, h + PAD);
  // 芝は本物と同じ市松模様。川の向こう (敵陣) は少し暗く
  for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
    const enemy = r < DATA.river[0], light = (r + c) % 2 === 0, th = sc.theme;      // 試合のアリーナから測った色 (無ければ草原)
    ctx.fillStyle = th ? (enemy ? (light ? th.elight : th.edark) : (light ? th.light : th.dark))
                       : (light ? "#9bd05f" : "#92c857");
    ctx.fillRect(X(c), Y(r), S + 0.5, S + 0.5);
  }
  // 川と岸
  const ry = Y(DATA.river[0]), rh = (DATA.river[1] - DATA.river[0]) * S;
  ctx.fillStyle = "#6b5a3e"; ctx.fillRect(X(0), ry - 3, w, rh + 6);
  ctx.fillStyle = sc.theme ? sc.theme.river : "#3fa7e0"; ctx.fillRect(X(0), ry, w, rh);
  ctx.fillStyle = "rgba(255,255,255,0.18)"; ctx.fillRect(X(0), ry + rh * 0.25, w, rh * 0.12);
  // 橋 (木の板)
  for (const bx of DATA.bridges) {
    const x0 = X(bx - DATA.bridge_half), bw = DATA.bridge_half * 2 * S;
    ctx.fillStyle = "#8a6238"; ctx.fillRect(x0 - 2, ry - 5, bw + 4, rh + 10);
    ctx.fillStyle = sc.theme ? sc.theme.bridge : "#c4975c"; ctx.fillRect(x0, ry - 3, bw, rh + 6);
    ctx.strokeStyle = "rgba(90,60,30,0.6)"; ctx.lineWidth = 1; ctx.beginPath();
    for (let k = 1; k < 5; k++) { const y = ry - 3 + (rh + 6) * k / 5; ctx.moveTo(x0, y); ctx.lineTo(x0 + bw, y); }
    ctx.stroke();
  }
  if ($("grid").checked) {
    ctx.strokeStyle = "rgba(0,0,0,0.08)"; ctx.lineWidth = 1; ctx.beginPath();
    for (let c = 0; c <= COLS; c++) { ctx.moveTo(X(c) + .5, Y(0)); ctx.lineTo(X(c) + .5, Y(ROWS)); }
    for (let r = 0; r <= ROWS; r++) { ctx.moveTo(X(0), Y(r) + .5); ctx.lineTo(X(COLS), Y(r) + .5); }
    ctx.stroke();
    ctx.fillStyle = "#6a6f76"; ctx.font = Math.max(8, Math.min(11, S * 0.5)) + "px sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    for (let c = 0; c < COLS; c++) ctx.fillText(c, X(c + .5), PAD / 2);
    for (let r = 0; r < ROWS; r++) ctx.fillText(r, PAD / 2, Y(r + .5));
  }
}

function hpBar(x, y, w, frac, color) {
  ctx.fillStyle = "rgba(0,0,0,0.55)"; ctx.fillRect(x - w / 2, y, w, 4);
  ctx.fillStyle = color; ctx.fillRect(x - w / 2, y, w * Math.max(0, Math.min(1, frac)), 4);
}

function rings(u, strong) {
  const m = u.m; if (!m.attacks) return;
  const col = m.side === "own" ? "47,111,222" : "216,67,59";
  ctx.lineWidth = strong ? 1.5 : 1;
  ctx.strokeStyle = "rgba(" + col + "," + (strong ? 0.9 : 0.35) + ")";
  ctx.fillStyle = "rgba(" + col + "," + (strong ? 0.08 : 0.03) + ")";
  ctx.beginPath(); ctx.arc(X(u.x), Y(u.y), (m.range + m.r) * S, 0, 7); ctx.fill(); ctx.stroke();
  if (m.sight > m.range + 0.01) {
    ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.arc(X(u.x), Y(u.y), (m.sight + m.r) * S, 0, 7); ctx.stroke();
    ctx.setLineDash([]);
  }
}

// 手札の表示: その時刻に分かっている、相手 (上) と自分 (下) の手札 4 枚と、次に来るカード。分からない枠は「?」
function chips(side, cards, next, who, elixir, guessed) {
  let h = "<span class='who'>" + who + "</span>";
  // エリクサー: 本物と同じ紫のしずくに数字。相手の値は bot の推定なので「推定」と添える
  if (elixir != null) h += "<span class='elixir' title='" + (guessed ? "bot の推定" : "画面から読んだ値") + "'>" + elixir + (guessed ? "<small>推定</small>" : "") + "</span>";
  h += "<span class='next'>次: " + (next ? shortName(next) : "?") + "</span>";
  for (const c of cards) {
    const name = c && c[0] ? shortName(c[0]) : "?";
    h += "<span class='cardchip " + side + (c && c[1] === false ? " off" : "") + "'>" + name + "</span>";
  }
  return h;
}
function drawHands() {
  const hs = sc.hands;
  $("handE").hidden = $("handO").hidden = !hs || !hs.length;
  if (!hs || !hs.length) return;
  let lo = 0, hi = hs.length - 1;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (hs[mid].t <= t + 1e-6) lo = mid; else hi = mid - 1; }
  const h = hs[lo];
  if (h === sc.shownHand) return;
  sc.shownHand = h;
  $("handE").innerHTML = chips("e", h.e, h.en, "相手", h.ee, true);
  $("handO").innerHTML = chips("o", h.o, h.on, "自分", h.oe, false);
}

function draw() {
  if (!sc) return;
  drawHands();
  drawField();
  const snap = snapshot(), units = snap.units;
  const focus = selected !== null ? selected : hover;
  ctx.save(); ctx.beginPath(); ctx.rect(X(0), Y(0), COLS * S, ROWS * S); ctx.clip();     // 円や線は盤面の外へはみ出さない
  if ($("all").checked) for (const u of units) if (!u.m.tower) rings(u, false);
  if (focus !== null && snap.pos.has(focus)) rings(snap.pos.get(focus), true);
  // 狙っている相手への線
  ctx.lineWidth = 1;
  for (const u of units) {
    const g = snap.pos.get(u.target); if (!g) continue;
    ctx.strokeStyle = u.m.side === "own" ? "rgba(47,111,222,0.55)" : "rgba(216,67,59,0.55)";
    ctx.beginPath(); ctx.moveTo(X(u.x), Y(u.y)); ctx.lineTo(X(g.x), Y(g.y)); ctx.stroke();
  }
  // 攻撃した瞬間
  ctx.lineWidth = 3;
  for (const s of snap.shots) {
    const a = snap.pos.get(s[0]), g = snap.pos.get(s[1]); if (!a || !g) continue;
    ctx.strokeStyle = a.m.side === "own" ? "rgba(47,111,222," + (1 - snap.k * 0.7) + ")" : "rgba(216,67,59," + (1 - snap.k * 0.7) + ")";
    ctx.beginPath(); ctx.moveTo(X(a.x), Y(a.y)); ctx.lineTo(X(g.x), Y(g.y)); ctx.stroke();
    ctx.fillStyle = "rgba(255,230,120,0.9)"; ctx.beginPath(); ctx.arc(X(g.x), Y(g.y), 4, 0, 7); ctx.fill();
  }
  ctx.restore();
  // 地上 → 空の順に描く
  units.sort((p, q) => (p.m.flying - q.m.flying) || (q.m.tower - p.m.tower) || (p.y - q.y));
  const fs = Math.max(9, Math.min(12, S * 0.55));
  ctx.font = "600 " + fs + "px -apple-system,'Hiragino Sans','Yu Gothic UI',sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
  for (const u of units) {
    const m = u.m, x = X(u.x), y = Y(u.y), r = Math.max(6, m.r * S), color = m.side === "own" ? OWN : ENEMY;
    const dark = m.side === "own" ? "#1f4fa8" : "#a52a24";
    ctx.globalAlpha = u.state === 0 ? 0.45 : 1;
    if (m.tower) {
      // タワー: 石の土台 + 陣営の色の屋根。キングタワーは大きく、王冠の印
      ctx.fillStyle = "#9a9a9a"; ctx.fillRect(x - r, y - r, r * 2, r * 2);
      ctx.strokeStyle = "#5f5f5f"; ctx.lineWidth = 2; ctx.strokeRect(x - r, y - r, r * 2, r * 2);
      ctx.fillStyle = color; ctx.fillRect(x - r * 0.7, y - r * 0.7, r * 1.4, r * 1.4);
      ctx.strokeStyle = dark; ctx.strokeRect(x - r * 0.7, y - r * 0.7, r * 1.4, r * 1.4);
    } else if (m.building) {
      ctx.fillStyle = "#b9a27c"; ctx.fillRect(x - r, y - r, r * 2, r * 2);
      ctx.strokeStyle = color; ctx.lineWidth = u.id === focus ? 4 : 2.5; ctx.strokeRect(x - r, y - r, r * 2, r * 2);
    } else {
      if (m.flying) { ctx.fillStyle = "rgba(0,0,0,0.18)"; ctx.beginPath(); ctx.ellipse(x, y + r * 0.9, r * 0.8, r * 0.35, 0, 0, 7); ctx.fill(); }   // 飛行は影を落とす
      const yy = m.flying ? y - r * 0.5 : y;
      ctx.fillStyle = m.side === "own" ? "#dbe8ff" : "#ffe1de"; ctx.strokeStyle = color; ctx.lineWidth = u.id === focus ? 4 : 2.5;
      ctx.beginPath(); ctx.arc(x, yy, r, 0, 7); ctx.fill(); ctx.stroke();
    }
    ctx.globalAlpha = 1;
    const top = y - r - (m.flying && !m.tower && !m.building ? r * 0.5 : 0);
    // 名前 (駒の中)
    const nfs = Math.max(8, Math.min(11, S * 0.5));
    ctx.font = "700 " + nfs + "px -apple-system,'Hiragino Sans','Yu Gothic UI',sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    if (m.tower) {
      ctx.fillStyle = "#fff"; ctx.fillText(String(u.hp), x, y);
    } else {
      ctx.lineWidth = 3; ctx.strokeStyle = "rgba(255,255,255,0.9)"; ctx.fillStyle = "#1c1f23";
      const ny = m.flying && !m.building ? y - r * 0.5 : y;
      ctx.strokeText(shortName(m.name), x, ny + r + nfs * 0.75); ctx.fillText(shortName(m.name), x, ny + r + nfs * 0.75);
    }
    // 本物と同じ並び: レベルの四角 (陣営の色、白い数字)、その右に体力ゲージ (減っているときだけ)
    const bs = Math.max(11, S * 0.62), bx = x - bs * 0.5 - (u.hp < m.max ? bs * 0.9 : 0), by = top - bs - 2;
    if (m.level) {
      ctx.fillStyle = color; ctx.strokeStyle = dark; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.roundRect(bx, by, bs, bs, 3); ctx.fill(); ctx.stroke();
      ctx.fillStyle = "#fff"; ctx.font = "800 " + (bs * 0.72) + "px -apple-system,sans-serif"; ctx.fillText(String(m.level), bx + bs / 2, by + bs / 2 + 0.5);
    }
    if (u.hp < m.max || m.tower) {
      const gw = bs * 1.9, gx = m.level ? bx + bs + 1 : x - gw / 2, gy = by + bs * 0.25, gh = bs * 0.5;
      ctx.fillStyle = m.side === "own" ? "#1b2d55" : "#55202a"; ctx.beginPath(); ctx.roundRect(gx, gy, gw, gh, 2); ctx.fill();
      ctx.fillStyle = m.side === "own" ? "#58c7f5" : "#e8456f"; ctx.beginPath(); ctx.roundRect(gx, gy, gw * Math.max(0, Math.min(1, u.hp / m.max)), gh, 2); ctx.fill();
    }
  }
  $("now").textContent = t.toFixed(1);
  // ゲーム内の時計 (リプレイの画面と見比べるとき、この表示が同じになるように合わせる)
  if (sc.clock0 != null) {
    let left = sc.clock0 - t, over = left < 0;
    if (over) left += 120;                                   // 延長タイム (2 分) の残り
    left = Math.max(0, Math.ceil(left));
    $("clock").textContent = (over ? "延長 " : "残り ") + Math.floor(left / 60) + ":" + String(left % 60).padStart(2, "0");
  } else $("clock").textContent = "";
  $("seek").value = t;
  panel(snap);
}

function panel(snap) {
  // タワー
  let rows = "<tr><th></th><th>HP</th><th>受けたダメージ</th></tr>", own = 0, enemy = 0;
  for (const key of ["enemy_king", "enemy_left", "enemy_right", "own_left", "own_right", "own_king"]) {
    let hp = 0, max = sc.towers[key].max;
    for (const u of snap.units) if (u.m.name === key) hp = u.hp;
    const cls = key.startsWith("own") ? "own" : "enemy";
    if (cls === "own") own += max - hp; else enemy += max - hp;
    rows += "<tr><td class='" + cls + "'>" + fullName(key) + "</td><td>" + (hp > 0 ? hp : "破壊") + " / " + max + "</td><td>" + (max - hp) + "</td></tr>";
  }
  rows += "<tr><th>合計</th><th colspan='2'>自分のタワー " + own + " / 敵のタワー " + enemy + "</th></tr>";
  $("towers").innerHTML = rows;
  // 選んだユニット
  const focus = selected !== null ? selected : hover, u = focus !== null ? snap.pos.get(focus) : null;
  if (u) {
    const m = u.m, g = snap.pos.get(u.target);
    $("info").innerHTML = "<b class='" + m.side + "'>" + sideName(m.side) + "の" + fullName(m.name) + "</b> (レベル " + m.level + ")　HP " + u.hp + " / " + m.max +
      "　位置 列 " + u.x.toFixed(1) + "・行 " + u.y.toFixed(1) + "<br>" +
      (m.attacks ? "攻撃 " + m.damage + " を " + m.hit_speed + " 秒ごと　射程 " + m.range + "　視界 " + m.sight + "　" : "攻撃しない　") +
      (m.speed ? "速さ " + m.speed + " マス/秒" : "動かない") + (m.bonly ? "　建物だけを狙う" : "") + (m.attacks && !m.air ? "　空は攻撃できない" : "") + "<br>" +
      (u.state === 0 ? "出現中" : u.state === 2 ? "攻撃中" : m.speed ? "移動中" : "待機中") + (g ? " → 狙い: " + sideName(g.m.side) + "の" + fullName(g.m.name) : "");
  } else $("info").textContent = focus !== null ? "(このユニットはもういません)" : "—";
  // 出来事
  let n = 0; while (n < sc.events.length && sc.events[n].t <= t + 1e-6) n++;
  const ended = t >= sc.duration - 1e-6, key = n + (ended ? 0.5 : 0);
  if (key !== logCount) {
    logCount = key; let html = "";
    for (let i = 0; i < n; i++) html += "<div>" + eventText(sc.events[i]) + "</div>";
    if (ended) html += "<div><b>終了</b>: 自分のタワーが受けた合計 " + sc.tower_damage.own + "、敵のタワーが受けた合計 " + sc.tower_damage.enemy +
      "。残り: " + (sc.units.length ? sc.units.map(u => sideName(u.side) + "の" + fullName(u.name) + " (HP " + Math.round(u.frac * 100) + "%)").join("、") : "なし") + "</div>";
    const log = $("log"); log.innerHTML = html; log.scrollTop = log.scrollHeight;
  }
}

// 自分の手への評価: 良い手で理由も正しい / 良い手だが理由が違う / 悪い手。付けた評価は下の欄に 1 行ずつ出るので、コピーして渡す
const MARKS = [["good+", "良い手・理由も正しい"], ["good", "良い手だが理由が違う"], ["bad", "悪い手"]];
const marks = {};
const KINDS = DATA.kinds || [];        // 敵の種類の訂正に選べる種類 (識別器が見分けられる種類)
function mark(k, m) {
  if (marks[k] === m || m === "") delete marks[k]; else marks[k] = m;
  $("marks").value = Object.keys(marks).map(x => x + " " + marks[x]).join("\n");
  logCount = -1; draw();
}
function esc(v) { return String(v).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c])); }
function eventText(e) {
  const who = "<span class='" + e.side + "'>" + sideName(e.side) + "</span>", tm = "<span class='t'>" + e.t.toFixed(1) + " 秒</span>";
  if (e.type === "deploy") return tm + who + "が " + fullName(e.name) + (e.count > 1 ? " " + e.count + " 体" : "") + (e.level ? " (レベル " + e.level + ")" : "") + " を 列 " + e.col + "・行 " + e.row + " に出した"
    + (e.why ? "<span class='why'>理由 [" + esc(e.tactic || "") + "]: " + esc(e.why) + "</span>" : "")
    + (e.fix ? "<span class='marks'><select onchange=\"mark('" + e.fix + "', this.value)\"><option value=''>種類が違うときは、正しい種類を選ぶ</option>"
        + KINDS.map(k => "<option value='" + k + "'" + (marks[e.fix] === k ? " selected" : "") + ">" + (k === "none" ? "コマではない" : fullName(k)) + "</option>").join("") + "</select></span>" : "")
    + (e.k ? "<span class='marks'>" + MARKS.map(m => "<button class='" + (marks[e.k] === m[0] ? "on " + (m[0] === "bad" ? "bad" : "good") : "") + "' onclick=\"mark('" + e.k + "','" + m[0] + "')\">" + m[1] + "</button>").join("") + "</span>" : "");
  if (e.type === "tower_down") return tm + "<b>" + fullName(e.name) + "が壊れた</b>";
  const why = e.cause === "lifetime" ? "寿命で消えた" : e.cause === "kamikaze" ? "攻撃して消えた" : "倒れた";
  return tm + who + "の" + fullName(e.name) + "が" + why;
}

function syncPlay() { $("play").textContent = playing ? "⏸ 停止" : "▶ 再生"; $("play").classList.toggle("on", playing); }
function tick(now) {
  if (playing) {
    t += Math.min(0.1, (now - lastTick) / 1000) * speed;
    if (t >= sc.duration) { t = sc.duration; playing = false; syncPlay(); }
    draw();
  }
  lastTick = now;
  requestAnimationFrame(tick);
}
function toggle() { if (!playing && t >= sc.duration - 1e-6) t = 0; playing = !playing; syncPlay(); draw(); }
function unitAt(ev) {
  const b = cv.getBoundingClientRect(), mx = (ev.clientX - b.left) * (cv.offsetWidth / b.width), my = (ev.clientY - b.top) * (cv.offsetHeight / b.height);
  let best = null, bd = 1e9;
  for (const u of snapshot().units) {
    const d = Math.hypot(X(u.x) - mx, Y(u.y) - my) - Math.max(8, u.m.r * S);
    if (d < 4 && d < bd) { bd = d; best = u.id; }
  }
  return best;
}

const pick = $("pick");
DATA.scenarios.forEach((s, i) => { const o = document.createElement("option"); o.value = i; o.textContent = (i + 1) + ". " + s.title; pick.appendChild(o); });
pick.addEventListener("change", () => load(+pick.value));
$("play").addEventListener("click", toggle);
$("restart").addEventListener("click", () => { t = 0; logCount = -1; playing = true; syncPlay(); draw(); });
for (const b of document.querySelectorAll(".spd")) b.addEventListener("click", () => {
  speed = +b.dataset.s; for (const o of document.querySelectorAll(".spd")) o.classList.toggle("on", o === b);
});
$("seek").addEventListener("input", () => { t = +$("seek").value; draw(); });
$("all").addEventListener("change", draw);
$("grid").addEventListener("change", draw);
cv.addEventListener("mousemove", ev => { const h = unitAt(ev); if (h !== hover) { hover = h; if (!playing) draw(); } });
cv.addEventListener("mouseleave", () => { hover = null; if (!playing) draw(); });
cv.addEventListener("click", ev => { const h = unitAt(ev); selected = h === selected ? null : h; draw(); });
document.addEventListener("keydown", ev => {
  if (ev.target.tagName === "SELECT" || ev.target.tagName === "INPUT" && ev.target.type !== "range" && ev.target.type !== "checkbox") return;
  if (ev.code === "Space") { ev.preventDefault(); toggle(); }
  else if (ev.code === "ArrowRight") { ev.preventDefault(); t = Math.min(sc.duration, t + 0.5); draw(); }
  else if (ev.code === "ArrowLeft") { ev.preventDefault(); t = Math.max(0, t - 0.5); draw(); }
});
window.addEventListener("resize", resize);
load(0);
resize();
requestAnimationFrame(tick);
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
