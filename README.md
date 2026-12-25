# ShogiAI-Py

フルスクラッチの将棋AIプロジェクトです（Python + ネイティブ C / ARM NEON 高速コア + HalfKP NNUE + Colab Pro GPU 学習）。  
**Floodgate (`wdoor.c.u-tokyo.ac.jp:4081`) 直結CSAクライアント** と **USIインターフェース**、**SPRT 統計的強さ検証**、**外部 USI エンジン対戦ツール** を備えています。

## ディレクトリ構成
```text
shogi-ai/
├── Makefile                        # ビルド・テスト・ベンチ・SPRT・Floodgate 起動
├── .github/workflows/ci.yml        # GitHub Actions CI (Linux gcc ビルド + 全テスト)
├── notebooks/
│   └── train_halfkp_nnue_colab.ipynb  # Colab Pro GPU 向け HalfKP NNUE 学習ノートブック
├── scripts/
│   ├── sprt_match.py               # 自己対局 SPRT 検定 (H0/H1 判定)
│   └── usi_match.py                # 外部 USI エンジン (やねうら王/Fairy-Stockfish等) 対戦
├── shogi_ai/
│   ├── native/
│   │   ├── shogi_core.c            # 高速探索エンジン (Lazy SMP / PVS / SEE / 強化評価)
│   │   └── nnue_halfkp.h           # HalfKP NNUE (int16/int8量子化 + ARM NEON 差分更新)
│   ├── fast_engine.py              # C コア ctypes ラッパー (.dylib / .so 自動検出)
│   ├── nnue_halfkp.py              # HalfKP 特徴抽出 & SHOGIAI_HALFKP1 バイナリ出力
│   ├── board.py / constants.py     # 厳密ルール (打ち歩詰め・二歩・千日手・入玉宣言)
│   ├── book.py                     # 序盤定跡
│   ├── search.py / eval.py / nnue.py
│   ├── benchmark.py                # 静的 Elo・戦術スイート・Floodgate 戦績集計
│   ├── usi.py / csa_client.py
│   └── train.py
├── run_floodgate.py                # Floodgate 直結ランナー
├── run_usi.py                      # USI エントリーポイント
├── bench_rating.py                 # 静的レーティング推移 CLI
└── tests/                          # 単体・E2E・整合性テスト一式
```

## ビルドとテスト

```bash
make build   # shogi_ai/native/libshogi_core.{dylib,so} をアトミックにビルド
make test    # 全テスト実行（合法手100%一致・HalfKP差分更新一致含む）
```

## Floodgate に参戦させる

```bash
# 手書き強化評価（C + 4スレッド Lazy SMP）
python3 -u run_floodgate.py \
  --user YOUR_USER \
  --password "floodgate-300-10F,YOUR_SECRET_TRIP" \
  --eval fast --threads 4 --tt-mb 64 --games 0 --delay-ms 1500

# HalfKP NNUE 学習済み重みを載せて参戦
python3 -u run_floodgate.py \
  --user YOUR_USER \
  --password "floodgate-300-10F,YOUR_SECRET_TRIP" \
  --eval fast --nnue-path weights/halfkp_v1.nnue \
  --threads 4 --tt-mb 64 --games 0 --delay-ms 1500
```

## HalfKP NNUE を Colab Pro (GPU) で学習する

1. [notebooks/train_halfkp_nnue_colab.ipynb](notebooks/train_halfkp_nnue_colab.ipynb) を Google Colab にアップロード
2. ランタイムを **GPU（A100 / L4 / T4）** に変更
3. セルを順に実行して `halfkp_v1.nnue`（`SHOGIAI_HALFKP1` 形式）をエクスポート
4. `weights/halfkp_v1.nnue` に配置して `--eval fast --nnue-path weights/halfkp_v1.nnue` で起動

## 強さの測定・比較

```bash
# 静的レーティング推移と Floodgate 実戦戦績
python3 bench_rating.py --show --floodgate
python3 bench_rating.py --label "v3_halfkp" --eval fast --threads 4 --games 4 --movetime 80 --floodgate

# SPRT 自己対局検証
python3 scripts/sprt_match.py --base fast --test fast --test-nnue weights/halfkp_v1.nnue --games 40 --movetime 100

# 外部 USI エンジン対戦
python3 scripts/usi_match.py --opponent /path/to/fairy-stockfish --games 20 --movetime 200
```
