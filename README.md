# ShogiAI

[![CI](https://github.com/omotimo/shogi-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/omotimo/shogi-ai/actions/workflows/ci.yml)
[![Live Dashboard](https://img.shields.io/badge/Dashboard-GitHub%20Pages-2ea44f)](https://omotimo.github.io/shogi-ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![C](https://img.shields.io/badge/C-ARM%20NEON%20%2F%20SDOT-555555)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-MPS%20%2F%20CUDA-EE4C2C)

フルスクラッチで開発している将棋 AI エンジンです。  
Python の厳密なルール実装・学習パイプラインと、**C / ARM NEON / ARMv8.2 SDOT** による高速探索コア、**HalfKP NNUE（`256x2` / `512x2` + SCReLU）**、**SPRT 統計的強さ検証**、**Floodgate（`wdoor.c.u-tokyo.ac.jp:4081`）直結 CSA クライアント** を統合しています。

---

## 主な技術的ハイライトと定量成果

| 領域 | 実装内容 | 実測結果 |
|---|---|---|
| **ネイティブ C 高速化** | Python 探索エンジンを C（`libshogi_core.{dylib,so}`）へ移植し、Split-64 ビットボード（`bb_lo/bb_hi` + `ctzll`）・4-way lockless TT・Lazy SMP 4スレッドを実装 | **~19.8k → 2.5–3.5M NPS（約 150 倍）** |
| **探索アルゴリズム** | PVS / LMR / Null Move / Singular Extensions / Continuation・Capture・Correction History / 1手・3手詰高速ソルバ（Mate-1 / Mate-3） | 旧 `v6` 比 **`+96 Elo`（25-14-1）**、`FS_L20_t150` で初の **`1-1`** |
| **NNUE 推論エンジン** | `SHOGIAI_HALFKP1`（256x2）および `SHOGIAI_HALFKP2`（512x2 + SCReLU）、遅延アキュムレータ（Lazy Update）、Finny Table（玉バケット差分キャッシュ）、ARMv8.2 SDOT 4行タイル化 | NNUE 推論速度 **`+95%`（v1）/ `+142%`（v2 512）** |
| **QAT 量子化 & 安定化** | PyTorch CSR コンパクト配列（100万局面を 319 MB に格納）、Straight-Through Estimator による QAT、Material Base 残差構成、残差クランプ | 量子化誤差 **`364 cp → 16 cp`**、SPRT 対 v6 **`+386 Elo` 改善**（`0-12 → 3-9`） |
| **信頼性・運用基盤** | macOS ワーカースレッド既定 512 KB スタックによる `SIGBUS` を特定し 8 MB へ拡張、`SO_KEEPALIVE` 自動再接続、対局間ホットリロード型スーパーバイザー | 39/39 単体・E2E テスト通過（GitHub Actions CI）、無停止で毎局最新チャンピオンへ自動更新 |

---

## アーキテクチャ

```mermaid
flowchart LR
    subgraph Core["Native C Core (shogi_ai/native/)"]
        C1["shogi_core.c<br/>Split-64 Bitboard / PVS / Lazy SMP / Mate-3"]
        C2["nnue_halfkp.h<br/>HalfKP v1 & v2 (SCReLU) / Finny / ARM SDOT"]
    end

    subgraph Runtime["Python Runtime & Protocols"]
        R1["fast_engine.py<br/>ctypes wrapper"]
        R2["board.py / book.py<br/>厳密ルール検証 & 定跡"]
        R3["usi.py / csa_client.py<br/>USI & Floodgate CSA (Ponder / 評価値送信)"]
        R4["floodgate_supervisor.py<br/>champion.json 自動リロード"]
    end

    subgraph ML["Training & Verification Pipeline"]
        M1["download / parse_floodgate_kifu.py<br/>generate_fs_dataset.py"]
        M2["train_halfkp_local.py / Colab Pro<br/>CSR + QAT (STE)"]
        M3["sprt_match.py / benchmark_ladder.py<br/>隔離プロセス SPRT & 多段ラダー"]
        M4["report_progress.py<br/>offline HTML dashboard"]
    end

    C1 <--> R1
    C2 <--> C1
    R1 <--> R2
    R1 <--> R3
    R4 --> R3
    M1 --> M2
    M2 --> C2
    M3 --> R3
    M3 --> M4
```

---

## クイックスタート

### 1. ビルドとテスト

```bash
make build   # shogi_ai/native/libshogi_core.{dylib,so} をアトミックにビルド
make test    # 全テスト実行（合法手100%一致・HalfKP差分更新一致・CI同等）
```

### 2. USI エンジンとして起動（将棋GUI連携）

```bash
python3 run_usi.py
```

### 3. Floodgate（CSA サーバー）への参戦・自動更新運用

```bash
# 直接起動
python3 -u run_floodgate.py \
  --user YOUR_USER \
  --password "floodgate-300-10F,YOUR_SECRET_TRIP" \
  --eval fast --threads 4 --tt-mb 128 --games 0 --delay-ms 1500

# 1局ごとに deploy/champion.json・バイナリ・定跡を自動リロードするスーパーバイザー
python3 -u scripts/floodgate_supervisor.py \
  --user YOUR_USER \
  --password "floodgate-300-10F,YOUR_SECRET_TRIP" \
  --verbose
```

> **補足**: 24/7 クラウド運用向けの設定（Dockerfile / docker-compose / systemd）は [deploy/README.md](deploy/README.md) にまとめています。

### 4. ベンチマーク・SPRT・外部エンジン対戦・ダッシュボード

```bash
# 静的ベンチマーク & Floodgate 戦績確認
python3 bench_rating.py --show --floodgate

# 隔離プロセス SPRT（C グローバル衝突を回避して厳密比較）
python3 scripts/sprt_match.py --base fast --test fast --test-nnue weights/halfkp_1m.nnue --games 40 --movetime 100

# Fairy-Stockfish 等との多段ラダー計測
python3 scripts/benchmark_ladder.py --label "my_run" --games-per-tier 2 --movetime 100 --threads 4

# 進捗可視化 HTML ダッシュボード生成
python3 scripts/report_progress.py   # -> benchmarks/dashboard.html
```

### 5. HalfKP NNUE の学習（ローカル M1 MPS / Colab Pro GPU）

- **ローカル（自動）**:
  ```bash
  python3 -u scripts/auto_train_and_eval.py \
    --data "data/fs_1m/train_*.jsonl.gz" \
    --label "halfkp_exp" \
    --out weights/halfkp_exp.nnue \
    --epochs 12 --batch-size 2048 --lr 2e-3
  ```
- **Google Colab Pro（GPU）**: [notebooks/train_halfkp_nnue_colab.ipynb](notebooks/train_halfkp_nnue_colab.ipynb) を開き、ランタイムを **A100 / L4 / T4** に設定して実行できます。

---

## ディレクトリ構成

```text
shogi-ai/
├── .github/workflows/ci.yml           # GitHub Actions CI (gcc ビルド + 全テスト)
├── Makefile                           # ビルド・テスト・ベンチ・SPRT・データ生成
├── shogi_ai/
│   ├── native/
│   │   ├── shogi_core.c               # C 探索エンジン (Bitboard / PVS / Lazy SMP / Mate-3)
│   │   └── nnue_halfkp.h              # HalfKP v1/v2 (SCReLU) + Finny + ARM NEON/SDOT
│   ├── fast_engine.py                 # ctypes ラッパー
│   ├── board.py / constants.py        # 厳密ルール (打ち歩詰め・二歩・千日手・入玉宣言)
│   ├── book.py                        # 序盤定跡ローダー
│   ├── benchmark.py                   # 戦術スイート・静的 Elo・戦績集計
│   ├── nnue_halfkp.py                 # 特徴抽出 & SHOGIAI_HALFKP{1,2} バイナリ出力
│   ├── usi.py / csa_client.py         # USI / Floodgate CSA (Ponder・評価値コメント対応)
│   └── search.py / eval.py / nnue.py / train.py
├── scripts/
│   ├── floodgate_supervisor.py        # 対局間ホットリロード型ランナー
│   ├── auto_train_and_eval.py         # 学習→Gate0→SPRT→ラダー→ダッシュボード自動化
│   ├── train_halfkp_local.py          # CSR + QAT (STE) 学習スクリプト
│   ├── download_floodgate_kifu.py     # Floodgate 公開棋譜ダウンローダー
│   ├── parse_floodgate_kifu.py        # 並列 `.csa` パーサー (静穏局面フィルタ)
│   ├── generate_fs_dataset.py         # Fairy-Stockfish 教師データ生成
│   ├── build_book.py                  # 定跡 JSON ビルダー
│   ├── sprt_match.py                  # 隔離プロセス SPRT 検定
│   ├── benchmark_ladder.py            # 外部 USI エンジン多段ラダー
│   └── report_progress.py             # オフライン SVG HTML ダッシュボード生成
├── deploy/                            # champion.json / Dockerfile / systemd / README
├── docs/
│   ├── ROADMAP.md                     # 技術マイルストーン・今後の開発計画
│   └── SWARM_MASTER_PLAN.md           # 自律改善ロードマップ
├── notebooks/                         # Colab Pro GPU 学習ノートブック
├── benchmarks/                        # openings.sfen / 履歴 JSONL / dashboard.html
└── tests/                             # 単体・E2E・整合性テスト (39 tests)
```

---

## ライセンス

[MIT License](LICENSE) — Copyright (c) 2026 omotimo
