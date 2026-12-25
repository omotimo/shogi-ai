#!/usr/bin/env python3
"""Generate an offline HTML progress dashboard (inline SVG charts) and Markdown summary."""

from __future__ import annotations

import argparse
import html
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HISTORY = ROOT / "benchmarks" / "history.jsonl"
DEFAULT_LADDER = ROOT / "benchmarks" / "ladder_history.jsonl"
DEFAULT_GAMES = ROOT / "games"
DEFAULT_OUT = ROOT / "benchmarks" / "dashboard.html"


def _load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _parse_csa_summary(games_dir: Path, username: str = "sisaku1") -> list[dict]:
    if not games_dir.is_dir():
        return []
    games = []
    for p in sorted(games_dir.glob("*.csa"), reverse=True):
        text = p.read_text(encoding="utf-8", errors="replace")
        name_b = ""
        name_w = ""
        start_time = ""
        moves = 0
        markers = []
        for raw in text.splitlines():
            line = raw.strip()
            if line.startswith("N+"):
                name_b = line[2:].strip()
            elif line.startswith("N-"):
                name_w = line[2:].strip()
            elif line.startswith("$START_TIME:"):
                start_time = line.split(":", 1)[1].strip()
            elif line.startswith("+") or line.startswith("-"):
                if len(line) >= 7:
                    moves += 1
            elif line.startswith("#"):
                markers.append(line)

        if name_b != username and name_w != username:
            continue
        color = "先手" if name_b == username else "後手"
        opp = name_w if name_b == username else name_b
        if any(m.startswith("#WIN") for m in markers):
            res = "WIN"
        elif any(m.startswith("#LOSE") for m in markers):
            res = "LOSE"
        elif any(m.startswith("#DRAW") or m.startswith("#SENNICHITE") for m in markers):
            res = "DRAW"
        else:
            res = "OTHER"
        games.append(
            {
                "file": p.name,
                "time": start_time or p.stem[:15],
                "color": color,
                "opponent": opp,
                "moves": moves,
                "result": res,
            }
        )
    return games


def _svg_line_chart(
    title: str,
    labels: list[str],
    values: list[float],
    color: str = "#38bdf8",
    unit: str = "",
    y_min_fixed: float | None = None,
    y_max_fixed: float | None = None,
) -> str:
    w, h = 540, 220
    pad_l, pad_r, pad_t, pad_b = 58, 24, 34, 48
    if not values:
        return f'<div class="chart-card"><h3>{html.escape(title)}</h3><p class="muted">データがありません</p></div>'

    vmin = min(values) if y_min_fixed is None else y_min_fixed
    vmax = max(values) if y_max_fixed is None else y_max_fixed
    if vmax <= vmin:
        vmax = vmin + 1.0
    span = vmax - vmin
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b

    pts = []
    dots = []
    xlabels = []
    n = len(values)
    for i, (lbl, val) in enumerate(zip(labels, values)):
        x = pad_l + (pw * i / max(1, n - 1)) if n > 1 else pad_l + pw / 2
        y = pad_t + ph - ((val - vmin) / span) * ph
        pts.append(f"{x:.1f},{y:.1f}")
        val_txt = f"{val:,.0f}" if abs(val) >= 100 else f"{val:.1f}"
        dots.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}" stroke="#0f172a" stroke-width="1.5">'
            f'<title>{html.escape(lbl)}: {val_txt}{html.escape(unit)}</title></circle>'
            f'<text x="{x:.1f}" y="{y - 9:.1f}" text-anchor="middle" fill="#e2e8f0" font-size="10">{val_txt}</text>'
        )
        short = lbl if len(lbl) <= 14 else lbl[:13] + "…"
        xlabels.append(
            f'<text x="{x:.1f}" y="{h - 14}" text-anchor="middle" fill="#94a3b8" font-size="10">{html.escape(short)}</text>'
        )

    grid = []
    for k in range(4):
        frac = k / 3
        gy = pad_t + ph - frac * ph
        gv = vmin + frac * span
        gv_txt = f"{gv:,.0f}" if abs(gv) >= 100 else f"{gv:.1f}"
        grid.append(
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{w - pad_r}" y2="{gy:.1f}" stroke="#334155" stroke-dasharray="3,3"/>'
            f'<text x="{pad_l - 8}" y="{gy + 3:.1f}" text-anchor="end" fill="#94a3b8" font-size="10">{gv_txt}</text>'
        )

    polyline = (
        f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{" ".join(pts)}"/>'
        if len(pts) > 1
        else ""
    )
    return (
        f'<div class="chart-card"><h3>{html.escape(title)}</h3>'
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="220">'
        f'{"".join(grid)}{polyline}{"".join(dots)}{"".join(xlabels)}'
        f"</svg></div>"
    )


def _collect_tier_names(ladder_rows: list[dict]) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for rec in ladder_rows:
        for t in rec.get("tiers", []):
            nm = t["name"]
            if nm not in seen:
                seen.add(nm)
                names.append(nm)
    return names


def _svg_ladder_chart(ladder_rows: list[dict]) -> str:
    w, h = 1100, 250
    pad_l, pad_r, pad_t, pad_b = 58, 24, 34, 52
    if not ladder_rows:
        return '<div class="chart-card wide"><h3>Fairy-Stockfish ラダー (Elo差)</h3><p class="muted">データがありません</p></div>'

    tier_names = _collect_tier_names(ladder_rows)
    palette = ["#38bdf8", "#a78bfa", "#34d399", "#fbbf24", "#f87171", "#f472b6", "#22d3ee"]
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b
    vmin, vmax = -320.0, 320.0
    span = vmax - vmin

    grid = []
    for gv in (-300, -150, 0, 150, 300):
        gy = pad_t + ph - ((gv - vmin) / span) * ph
        stroke = "#64748b" if gv == 0 else "#334155"
        dash = "" if gv == 0 else ' stroke-dasharray="3,3"'
        grid.append(
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{w - pad_r}" y2="{gy:.1f}" stroke="{stroke}"{dash}/>'
            f'<text x="{pad_l - 8}" y="{gy + 3:.1f}" text-anchor="end" fill="#94a3b8" font-size="10">{gv:+d}</text>'
        )

    n_groups = len(ladder_rows)
    n_tiers = max(1, len(tier_names))
    group_w = pw / max(1, n_groups)
    bar_w = min(28.0, (group_w * 0.78) / n_tiers)
    zero_y = pad_t + ph - ((0 - vmin) / span) * ph

    bars = []
    labels = []
    for gi, rec in enumerate(ladder_rows):
        gx = pad_l + gi * group_w + group_w / 2
        total_bw = bar_w * n_tiers
        start_x = gx - total_bw / 2
        t_map = {t["name"]: t for t in rec.get("tiers", [])}
        for ti, tn in enumerate(tier_names):
            t = t_map.get(tn)
            if t is None:
                continue
            elo = float(t["elo_diff"])
            y = pad_t + ph - ((elo - vmin) / span) * ph
            top = min(y, zero_y)
            bh = max(2.0, abs(y - zero_y))
            bx = start_x + ti * bar_w
            col = palette[ti % len(palette)]
            bars.append(
                f'<rect x="{bx:.1f}" y="{top:.1f}" width="{bar_w - 2:.1f}" height="{bh:.1f}" rx="2" fill="{col}">'
                f'<title>{html.escape(rec["label"])} / {html.escape(tn)}: {elo:+.0f} Elo ({t["wins"]}-{t["losses"]}-{t["draws"]})</title></rect>'
            )
        lbl = rec["label"] if len(rec["label"]) <= 20 else rec["label"][:19] + "…"
        labels.append(
            f'<text x="{gx:.1f}" y="{h - 16}" text-anchor="middle" fill="#cbd5e1" font-size="10">{html.escape(lbl)}</text>'
        )

    legend = " ".join(
        f'<span class="leg"><i style="background:{palette[i % len(palette)]}"></i>{html.escape(tn)}</span>'
        for i, tn in enumerate(tier_names)
    )
    return (
        f'<div class="chart-card wide"><h3>Fairy-Stockfish ラダー (Elo差, 0=互角)</h3>'
        f'<div class="legend">{legend}</div>'
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="250">{"".join(grid)}{"".join(bars)}{"".join(labels)}</svg></div>'
    )


def _estimate_rank_milestone(ladder_rows: list[dict]) -> dict:
    """Estimate current Floodgate Elo band and human-equivalent rank from best handcrafted/promoted ladder."""
    best_tier = "none"
    best_score = -1.0
    target_row = None
    for rec in reversed(ladder_rows):
        if "halfkp" not in rec.get("label", "").lower():
            target_row = rec
            break
    if target_row is None and ladder_rows:
        target_row = ladder_rows[-1]
    if target_row is None:
        return {
            "elo_band": "未計測",
            "human_rank": "未計測",
            "note": "ベンチマークを実行すると目安が表示されます",
            "progress_pct": 0,
        }
    t_map = {t["name"]: t for t in target_row.get("tiers", [])}

    def _wr(name: str) -> float:
        t = t_map.get(name)
        if not t:
            return -1.0
        n = t["wins"] + t["losses"] + t["draws"]
        return (t["wins"] + 0.5 * t["draws"]) / n if n > 0 else -1.0

    if _wr("FS_L20_t150") >= 0.5:
        return {"elo_band": "約 2800〜3100 Elo", "human_rank": "プロ棋士クラス", "note": "次の壁: 藤井聡太超え (3200〜3400+)", "progress_pct": 72}
    if _wr("FS_L18_t100") >= 0.5:
        return {"elo_band": "約 2400〜2700 Elo", "human_rank": "奨励会二〜三段相当", "note": "次の壁: FS_L20 (プロ棋士相当)", "progress_pct": 58}
    if _wr("FS_L14_t100") >= 0.5:
        return {"elo_band": "約 2000〜2300 Elo", "human_rank": "アマ四〜五段（県代表）相当", "note": "次の壁: FS_L18 → FS_L20 → 藤井聡太(3200+) → シンデン(4000+)", "progress_pct": 44}
    if _wr("FS_L10_t100") >= 0.5:
        return {"elo_band": "約 1700〜2000 Elo", "human_rank": "アマ二〜三段相当", "note": "次の壁: FS_L14 (アマ四〜五段相当)", "progress_pct": 32}
    return {"elo_band": "約 1300〜1600 Elo", "human_rank": "アマ初段前後", "note": "次の壁: FS_L10", "progress_pct": 20}


def build_dashboard_html(
    history_rows: list[dict],
    ladder_rows: list[dict],
    games: list[dict],
    username: str = "sisaku1",
) -> str:
    labels = [r["label"] for r in history_rows]
    nps_vals = [float(r["nps"]) for r in history_rows]
    depth_vals = [float(r["avg_depth"]) for r in history_rows]
    tac_vals = [
        (float(r["tactical_solved"]) / max(1.0, float(r["tactical_total"]))) * 100.0
        for r in history_rows
    ]

    latest = history_rows[-1] if history_rows else None
    latest_ladder = ladder_rows[-1] if ladder_rows else None
    fs10_txt = "-"
    if latest_ladder:
        for t in latest_ladder["tiers"]:
            if "L10" in t["name"]:
                fs10_txt = f"{t['wins']}-{t['losses']}-{t['draws']} ({t['elo_diff']:+.0f})"

    wins = sum(1 for g in games if g["result"] == "WIN")
    losses = sum(1 for g in games if g["result"] == "LOSE")
    draws = sum(1 for g in games if g["result"] == "DRAW")

    kpis = [
        ("最新 NPS", f"{latest['nps']:,}" if latest else "-", latest["label"] if latest else ""),
        ("最新 平均深さ", f"{latest['avg_depth']:.1f}" if latest else "-", "ply"),
        (
            "最新 戦術正答率",
            f"{latest['tactical_solved']}/{latest['tactical_total']} ({tac_vals[-1]:.1f}%)" if latest else "-",
            "fixed suite",
        ),
        ("最新 FS_L10 (100ms)", fs10_txt, latest_ladder["label"] if latest_ladder else ""),
        ("Floodgate 実戦", f"{wins}勝 {losses}敗 {draws}分", username),
    ]
    kpi_html = "".join(
        f'<div class="kpi"><div class="kpi-label">{html.escape(k)}</div>'
        f'<div class="kpi-val">{html.escape(v)}</div>'
        f'<div class="kpi-sub">{html.escape(s)}</div></div>'
        for k, v, s in kpis
    )

    hist_trs = "".join(
        f"<tr><td>{html.escape(r['timestamp'])}</td><td><code>{html.escape(r['label'])}</code></td>"
        f"<td>{html.escape(r.get('engine_type',''))}</td><td>{r.get('threads',0)}</td>"
        f"<td class='num'>{r['nps']:,}</td><td class='num'>{r['avg_depth']:.1f}</td>"
        f"<td class='num'>{r['tactical_solved']}/{r['tactical_total']}</td>"
        f"<td class='num'>{r['match_wins']}-{r['match_losses']}-{r['match_draws']}</td>"
        f"<td class='num'><b>{r['static_elo']}</b></td></tr>"
        for r in reversed(history_rows)
    )

    tier_names = _collect_tier_names(ladder_rows)
    ladder_trs = []
    for rec in reversed(ladder_rows):
        t_map = {t["name"]: t for t in rec.get("tiers", [])}
        tier_cells = "".join(
            f"<td class='num'>{t_map[tn]['wins']}-{t_map[tn]['losses']}-{t_map[tn]['draws']} ({t_map[tn]['elo_diff']:+.0f})</td>"
            if tn in t_map
            else "<td class='num muted'>-</td>"
            for tn in tier_names
        )
        ladder_trs.append(
            f"<tr><td>{html.escape(rec['timestamp'])}</td><td><code>{html.escape(rec['label'])}</code></td>"
            f"<td><code>{html.escape(rec.get('nnue_path') or 'handcrafted')}</code></td>{tier_cells}</tr>"
        )
    tier_hdr = "".join(f"<th class='num'>{html.escape(tn)}</th>" for tn in tier_names)

    game_trs = "".join(
        f"<tr><td>{html.escape(g['time'])}</td><td>{html.escape(g['color'])}</td>"
        f"<td>{html.escape(g['opponent'])}</td><td class='num'>{g['moves']}</td>"
        f"<td class='res-{g['result'].lower()}'>{html.escape(g['result'])}</td></tr>"
        for g in games[:30]
    )

    milestone = _estimate_rank_milestone(ladder_rows)
    milestone_html = (
        f'<div class="section milestone">'
        f'<h2>棋力目安 & ロードマップ達成度（目標: シンデン 4000+）</h2>'
        f'<div class="ms-row">'
        f'<span><b>現在地:</b> {html.escape(milestone["human_rank"])}（{html.escape(milestone["elo_band"])}）</span>'
        f'<span class="muted">{html.escape(milestone["note"])}</span>'
        f'</div>'
        f'<div class="ms-bar"><div class="ms-fill" style="width:{milestone["progress_pct"]}%"></div></div>'
        f'<div class="ms-ticks"><span>アマ初段(1500)</span><span>アマ四〜五段(2100)</span><span>プロ相当(2900)</span><span>藤井聡太(3300+)</span><span>シンデン(4000+)</span></div>'
        f'</div>'
    )

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8"/>
<title>ShogiAI Progress Dashboard</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:#0f172a; color:#e2e8f0; margin:0; padding:24px; }}
  h1 {{ margin:0 0 6px; font-size:24px; }}
  .sub {{ color:#94a3b8; font-size:13px; margin-bottom:20px; }}
  .milestone {{ border-color:#38bdf8 !important; }}
  .ms-row {{ display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px; margin-bottom:8px; font-size:14px; }}
  .ms-bar {{ height:12px; background:#0f172a; border-radius:999px; overflow:hidden; margin-bottom:6px; border:1px solid #334155; }}
  .ms-fill {{ height:100%; background:linear-gradient(90deg, #38bdf8, #a78bfa, #34d399); border-radius:999px; }}
  .ms-ticks {{ display:flex; justify-content:space-between; font-size:11px; color:#94a3b8; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px; margin-bottom:20px; }}
  .kpi {{ background:#1e293b; border:1px solid #334155; border-radius:10px; padding:14px 16px; }}
  .kpi-label {{ color:#94a3b8; font-size:12px; }}
  .kpi-val {{ font-size:22px; font-weight:700; margin:4px 0; color:#f8fafc; }}
  .kpi-sub {{ color:#64748b; font-size:11px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(460px,1fr)); gap:14px; margin-bottom:20px; }}
  .chart-card {{ background:#1e293b; border:1px solid #334155; border-radius:10px; padding:14px; }}
  .chart-card.wide {{ grid-column:1 / -1; }}
  .chart-card h3 {{ margin:0 0 8px; font-size:15px; color:#f1f5f9; }}
  .legend {{ font-size:12px; color:#cbd5e1; margin-bottom:6px; display:flex; gap:14px; flex-wrap:wrap; }}
  .leg i {{ display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:5px; vertical-align:middle; }}
  .section {{ background:#1e293b; border:1px solid #334155; border-radius:10px; padding:14px 16px; margin-bottom:16px; overflow-x:auto; }}
  .section h2 {{ margin:0 0 10px; font-size:16px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ padding:7px 10px; border-bottom:1px solid #334155; text-align:left; white-space:nowrap; }}
  th {{ color:#94a3b8; font-weight:600; }}
  td.num, th.num {{ text-align:right; }}
  code {{ background:#0f172a; padding:2px 6px; border-radius:4px; color:#38bdf8; }}
  .res-win {{ color:#34d399; font-weight:700; }}
  .res-lose {{ color:#f87171; font-weight:700; }}
  .res-draw {{ color:#fbbf24; font-weight:700; }}
  .muted {{ color:#64748b; }}
</style>
</head>
<body>
  <h1>ShogiAI 強さ・学習進捗ダッシュボード</h1>
  <div class="sub">生成時刻: {now_str} / 対象アカウント: <code>{html.escape(username)}</code></div>
  {milestone_html}
  <div class="kpis">{kpi_html}</div>
  <div class="grid">
    {_svg_ladder_chart(ladder_rows)}
    {_svg_line_chart("NPS 推移", labels, nps_vals, color="#38bdf8", unit=" nps")}
    {_svg_line_chart("平均到達深さ 推移", labels, depth_vals, color="#a78bfa", unit=" ply")}
    {_svg_line_chart("戦術スイート正答率 (%)", labels, tac_vals, color="#34d399", unit="%", y_min_fixed=0.0, y_max_fixed=100.0)}
  </div>
  <div class="section">
    <h2>Fairy-Stockfish ラダー履歴</h2>
    <table><thead><tr><th>時刻</th><th>ラベル</th><th>評価</th>{tier_hdr}</tr></thead><tbody>{''.join(ladder_trs)}</tbody></table>
  </div>
  <div class="section">
    <h2>静的ベンチマーク履歴</h2>
    <table><thead><tr><th>時刻</th><th>ラベル</th><th>種類</th><th>T</th><th class="num">NPS</th><th class="num">深さ</th><th class="num">戦術</th><th class="num">対基準</th><th class="num">静的Elo</th></tr></thead><tbody>{hist_trs}</tbody></table>
  </div>
  <div class="section">
    <h2>Floodgate 最近の対局 ({len(games)}局)</h2>
    <table><thead><tr><th>日時</th><th>手番</th><th>対戦相手</th><th class="num">手数</th><th>結果</th></tr></thead><tbody>{game_trs}</tbody></table>
  </div>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate HTML progress dashboard and Markdown summary")
    parser.add_argument("--history", default=str(DEFAULT_HISTORY))
    parser.add_argument("--ladder", default=str(DEFAULT_LADDER))
    parser.add_argument("--games-dir", default=str(DEFAULT_GAMES))
    parser.add_argument("--user", default="sisaku1")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()

    history_rows = _load_jsonl(Path(args.history))
    ladder_rows = _load_jsonl(Path(args.ladder))
    games = _parse_csa_summary(Path(args.games_dir), username=args.user)

    out_html = build_dashboard_html(history_rows, ladder_rows, games, username=args.user)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(out_html, encoding="utf-8")

    print(f"Generated dashboard: {out_path}")
    if history_rows:
        r = history_rows[-1]
        print(
            f"Latest bench: {r['label']} | NPS={r['nps']:,} | depth={r['avg_depth']:.1f} | "
            f"tactical={r['tactical_solved']}/{r['tactical_total']} | static_Elo={r['static_elo']}"
        )
    if ladder_rows:
        lr = ladder_rows[-1]
        tiers_str = " / ".join(
            f"{t['name']}:{t['wins']}-{t['losses']}-{t['draws']}({t['elo_diff']:+.0f})"
            for t in lr["tiers"]
        )
        print(f"Latest ladder: {lr['label']} | {tiers_str}")
    wins = sum(1 for g in games if g["result"] == "WIN")
    losses = sum(1 for g in games if g["result"] == "LOSE")
    draws = sum(1 for g in games if g["result"] == "DRAW")
    print(f"Floodgate ({args.user}): {len(games)} games ({wins}W-{losses}L-{draws}D)")


if __name__ == "__main__":
    main()
