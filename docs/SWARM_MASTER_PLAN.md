# ShogiAI 自律強化 Swarm マスタープラン（目標: Floodgate 推定 3,500+ Elo）

最終更新: 2026-12-25 / 基準コミット: `5d496fe`

---

## 1. 現在のベースライン（commit `5d496fe`）

| 構成 | NPS (4T) | 平均深さ | 戦術 | 静的Elo | 対 `v6` SPRT (12局) | Fairy-Stockfish ラダー |
|---|---:|---:|---:|---:|---:|---|
| **現行チャンピオン `v6_mate1_ponder`（手作り評価）** | `2,515,423` | `11.0` | `14/18` | `1382` | 基準 | L6 `2-0` / L10 `1-1` / L14 `2-0` / L18 `0-2` / L20 `0-2` |
| **最新 NNUE `v6_halfkp_1m_opt`（Lazy+NEON+`±500 cp` クランプ）** | `1,214,054` | `10.0` | `14/18` | `1382` | `3-9-0` (`-173 Elo`) | L6 **`2-0`** / L10 **`2-0`** / L14 `1-1` / L18 `0-2` / L20 `0-2` |
| `sisaku2_v1.nnue`（Floodgate 7.2万局面・最適化前） | `840,679` | `8.0` | `14/18` | `1147` | `0-12-0` | 全ティア `0-2` |

### 手元ディスク上の資産（`.gitignore` 対象）
- `data/fs_1m/`: **1,002,176 局面**（Fairy-Stockfish Skill_Level=20、37 shards `.jsonl.gz`）
- `data/floodgate_raw/`: **1,200 局**（2026/12/18–12/24 Floodgate 公開 `.csa`）
- `data/sisaku2_fg/`: **72,049 静穏局面**（有効採用率 96.7%）
- `data/book.json`: **589 局面 / 701 手**（57 KB）
- `weights/halfkp_1m.nnue`（`val_corr=0.8696`, `val_mae_cp=279.6 cp`, `max_quant_err_cp=16.0 cp`）
- `weights/sisaku2_v1.nnue`（`val_corr=0.8241`, `val_mae_cp=333.3 cp`, `max_quant_err_cp=20.3 cp`）

---

## 2. 自律開発で到達できる強さの上限（現実的ロードマップ）

| フェーズ | Floodgate 推定 Elo | 人間棋力目安 | 到達手段 |
|---|---:|---|---|
| **現在地** | **~2,200–2,400** | アマ高段〜奨励会級 | `v6_mate1_ponder`（手作り評価） / `halfkp_1m_opt`（L10 `2-0`, L14 `1-1`） |
| **Phase 1** | **~2,600–2,900** | **奨励会三段〜プロ四段** | 残差クランプ最適化で NNUE が `v6` 超え（`PROMOTE`）、C 探索強化（SEE, ProbCut, 2-ply cont-hist, LMR 調整, Null Move verification, Mate-3 solver, TT prefetch）、校正済み USI アンカーラダー追加 |
| **Phase 2** | **~3,100–3,500** | **A級トッププロ〜藤井聡太クラス** | Floodgate 4000+ 公開棋譜を **5,000–10,000+ 局** 収集、ストリーミング学習（3M–10M 局面対応）、`HalfKP 512x2-32-32` + SCReLU + 学習時ソフトクランプ、`data/book.json` 5,000+ 局面化 |
| **Phase 3（M1 8GB 上限）** | **~3,500–3,700** | 人間上限超え | ビットボード／高速利きテーブル、Finny Table（玉バケット差分キャッシュ）、反復自己対戦＋Floodgate 4000+ 蒸留 |
| **それ以上（シンデン超え）** | **4,000–4,300+** | 現代最強 AI 群 | **数億局面規模の教師データ＋Colab Pro (A100/L4) やクラウド GPU が必須**（手元 M1 8GB の計算資源では到達不可） |

> **本 Swarm の終了目標**: `FS_L20_t150 >= 50%`（Floodgate 推定 **3,500+ Elo**）、または手元 M1 8GB で可能な Phase 1〜3 の改善をすべてやり切って SPRT 改善が収束するまでノンストップで実行する。

---

## 3. Swarm 役割分担とワークスペース

| メンバー名 | `workspace` | モデル推奨 | 主な担当範囲 |
|---|---|---|---|
| `search-eng` | `share` | `gemini-helium-medium` | `shogi_ai/native/shogi_core.c` / `nnue_halfkp.h`（クランプ幅スイープ、SEE、ProbCut、2-ply cont-hist、LMR、Null Move verification、Mate-3、TT prefetch、Finny Table、ビットボード化） |
| `nnue-eng` | `share` | `gemini-helium-medium` | `scripts/train_halfkp_local.py` / `shogi_ai/nnue_halfkp.py`（ストリーミング学習、残差ソフトクランプ、`SCReLU`、`512x2-32-32`、Floodgate 4000+ 混在データ学習、QAT） |
| `data-book-eng` | `share` | `gemini-helium-medium` | `scripts/download_floodgate_kifu.py` / `scripts/parse_floodgate_kifu.py` / `scripts/build_book.py` / `scripts/benchmark_ladder.py`（5,000–10,000+ 局の Floodgate 4000+ 収集、定跡 5,000+ 局面化、校正済み高 Elo アンカー追加） |
| `verifier` | `inherit` | `gemini-4-neon-medium` | 全変更のゲートキーパー。`make test`、隔離プロセス SPRT（`scripts/sprt_match.py`）、ラダー計測（`scripts/benchmark_ladder.py`）、`benchmarks/dashboard.html` 更新、`main` マージ判断＆`git push` |

---

## 4. ノンストップ改善ループ（フェーズ順）

### Phase 1: `v6` 超え（`PROMOTE`）＆ C 探索強化
1. **残差クランプ幅スイープ（`search-eng` → `verifier`）**
   - `evaluate(b)` の NNUE 残差クランプ幅を `±250 / ±350 / ±400 / ±500 cp` で比較（12〜24局 SPRT vs `v6` 手作り）。
   - 最良値で `weights/halfkp_1m.nnue` が `v6` を上回ったらチャンピオン昇格（`PROMOTE`）。
2. **探索アルゴリズム強化（`search-eng` → `verifier`）**
   - **Static Exchange Evaluation (SEE)** による駒取りの並び替え・静止探索枝刈り
   - **ProbCut**、**2-ply Continuation History**、**LMR テーブル再調整**
   - **Null Move Verification Search**（終盤ツクツワン対策）
   - **Mate-3（3手詰）高速ソルバ**、**TT Prefetch**
   - 各変更は必ず単独で SPRT（対現行チャンピオン）を通過したもののみ採用。
3. **評価基盤強化（`data-book-eng` → `verifier`）**
   - `scripts/benchmark_ladder.py` に公開高レート USI アンカー（またはノード制限段階アンカー）を追加し、絶対レート誤差を縮小。

### Phase 2: データ・定跡・NNUE 大規模化（3,100–3,500 Elo）
1. **Floodgate 4000+ 棋譜の大量収集（`data-book-eng`）**
   - `data/floodgate_raw/` を 1,200 局 → **5,000–10,000+ 局** に拡張。
   - `parse_floodgate_kifu.py` で高レート局を抽出し、`data/sisaku2_fg/` を数十万局面規模へ増強。
   - `data/book.json` を **5,000+ 局面** 規模に拡張。
2. **ストリーミング学習＋アーキテクチャ刷新（`nnue-eng` → `verifier`）**
   - `data/fs_1m/`（100万）＋ `data/sisaku2_fg/`（Floodgate 実戦）のブレンド学習。
   - **学習時ソフトクランプ（`tanh` または `clamp`）** で推論時のハルシネーションを根絶。
   - **`HalfKP 512x2-32-32`** / **`SCReLU`**（2乗クリップ ReLU）の実装・C 側 NEON 追従（`search-eng` 連携）。
   - M1 8GB 上で OOM しない shard ストリーミング DataLoader を実装し、3M–10M 局面規模へ。

### Phase 3: M1 上限追求（3,500–3,700 Elo）
1. **Finny Table（玉バケット差分キャッシュ）**（`search-eng`）: 玉移動時のフルリフレッシュコストを劇的に削減。
2. **高速攻撃・ビットボード最適化**（`search-eng`）: 合法手生成と `is_square_attacked` を高速化し NPS を再加速。
3. **反復自己対戦＋蒸留ループ**（`nnue-eng` + `data-book-eng` + `verifier`）: 強化済みチャンピオンで生成した静穏局面＋Floodgate 4000+ 教師で再学習 → SPRT → 昇格を繰り返す。

---

## 5. 絶対遵守の安全・運用ルール

1. **本番 Floodgate デーモン保護＆自動昇格**: 稼働中の `run_floodgate.py`（`sisaku1`）は**対局中に絶対に kill / 再起動しない**。`verifier` が新しいチャンピオン（SPRT 勝者）を `main` にマージした際は、必ず `deploy/champion.json` を更新して `make build`（`libshogi_core.dylib` のアトミック差し替え）を実行する。`scripts/floodgate_supervisor.py` が次の対局開始前に最新のバイナリ・`deploy/champion.json`・`data/book.json` を自動ロードして無停止で強化を反映する。
2. **厳格な SPRT 採択ゲート**: `make test`（全テスト通過）＋隔離プロセス SPRT（`scripts/sprt_match.py`）で現行チャンピオンに勝った変更のみ `main` にマージする。
3. **Public リポジトリ安全ルール厳守**: [`.agents/rules/public-repo-safety.md`](../.agents/rules/public-repo-safety.md) に従い、秘密情報・Floodgate トリップ・個人メール・ローカルパス・`data/`・`weights/*.nnue`・`logs/`・`games/*.csa` は**絶対に GitHub へコミットしない**。コミット時の `git config user.email` は必ず `241403648+omotimo@users.noreply.github.com` を使うこと。
4. **ダッシュボード常時更新**: フェーズ節目ごとに `scripts/benchmark_ladder.py` → `scripts/report_progress.py` を回し、`benchmarks/dashboard.html` と `origin/main` を更新する。
5. **ノンストップ実行**: ユーザー確認待ちで停止せず、各ワーカーを並列稼働させて Phase 1 → Phase 2 → Phase 3 を自律的に推進する。
