# ShogiAI-Py

Python（NumPyのみ依存）でフルスクラッチ実装した将棋AIです。  
**Floodgate (`wdoor.c.u-tokyo.ac.jp:4081`) へGUIなしで直接参戦できるCSAクライアント**、**USIインターフェース**、**差分更新付きNNUE評価関数＋学習パイプライン**を備えています。

## 特徴
- **厳密な将棋ルール (`shogi_ai/board.py`)**
  - 合法手生成（ピン・王手放置禁止・二歩・行き所のない駒・**打ち歩詰め**対応）
  - 千日手・連続王手の千日手判定、27点法（CSA入玉宣言勝ち）判定
  - Zobristハッシュ差分更新、SFEN / USI / CSA 相互変換
- **探索エンジン (`shogi_ai/search.py`)**
  - 反復深化 + Aspiration Windows + PVS (NegaScout)
  - 置換表（TT）、静止探索（Delta Pruning）、Null Move Pruning、Reverse Futility Pruning、LMR、王手延長
  - Killer / History / MVV-LVA オーダリング
  - フィッシャー・秒読み対応の時間管理（通信遅延バッファ付き）
- **評価関数**
  - `ClassicalEvaluator` (`shogi_ai/eval.py`): 駒割＋PST＋玉の堅さ＋手番ボーナス
  - `NNUEEvaluator` (`shogi_ai/nnue.py`): 2視点アキュムレータ（`2344 -> 128x2 -> 32 -> 32 -> 1`）を**差分更新**
- **序盤定跡 (`shogi_ai/book.py`)**: 矢倉・角換わり・相掛かり・横歩取り・四間飛車・中飛車等の基本定跡を内蔵

## 環境セットアップ
Python 3.10+ と `numpy` が必要です。

```bash
cd <repo-root>
python3 -m pip install -e .
```
（または `numpy` が入っていればインストール不要でそのまま実行できます。）

## Floodgate に参戦させる方法

Floodgate は事前登録不要のCSAサーバー（`wdoor.c.u-tokyo.ac.jp:4081`）です。  
パスワードには **`floodgate-300-10F,<任意の識別文字列>`**（5分切れ負け＋1手10秒フィッシャー）を指定します。

```bash
# 高速ネイティブ C 版（Lazy SMP 4スレッド・強化評価関数）で連続参戦
clang -O3 -shared -fPIC -pthread -o shogi_ai/native/libshogi_core.dylib shogi_ai/native/shogi_core.c -lm
python3 run_floodgate.py \
  --user my_shogi_ai_fast \
  --password floodgate-300-10F,change_this_secret \
  --eval fast \
  --threads 4 \
  --tt-mb 64 \
  --games 0

# クラシック評価で参戦（1局だけ試す場合）
python3 run_floodgate.py \
  --user my_shogi_ai_01 \
  --password floodgate-300-10F,change_this_secret \
  --eval classical \
  --games 1 \
  --delay-ms 1500

# 連続自動対局（無制限: --games 0）
python3 run_floodgate.py \
  --user my_shogi_ai_01 \
  --password floodgate-300-10F,change_this_secret \
  --eval classical \
  --games 0

# 学習済み NNUE 重みで参戦
python3 run_floodgate.py \
  --user my_shogi_ai_nnue \
  --password floodgate-300-10F,change_this_secret \
  --eval nnue \
  --nnue-path weights/nnue.npz \
  --games 0
```

- 対局は通常 **毎時0分・30分** ごとにマッチメイクされます。
- 終了した対局は自動で `games/*.csa` に棋譜保存されます。

## NNUE の学習

```bash
# 1) クラシック評価からの高速蒸留（まずはこれで初期モデルを作成）
python3 train_nnue.py --mode distill --positions 2000 --epochs 10 --output weights/nnue.npz

# 2) 自己対局データ生成 + 学習
python3 train_nnue.py --mode selfplay --games 20 --nodes 600 --epochs 10 --output weights/nnue.npz

# 3) Floodgate 等で保存した CSA 棋譜 (games/*.csa) から学習
python3 train_nnue.py --mode csa --csa-dir games --epochs 10 --output weights/nnue.npz
```

## ShogiHome / 将棋所（USI）に登録する
エンジン実行ファイルとして `python3 <repo-root>/run_usi.py` を指定するか、シェルスクリプト経由で登録してください。

主なUSIオプション:
- `EvalType`: `classical` / `nnue`
- `NNUEFile`: NNUE重み（`.npz`）のパス
- `UseBook`: `true` / `false`
- `NetworkDelay`: 通信遅延バッファ（ms、既定値 `1500`）

## テスト実行

```bash
python3 -m unittest discover -s tests -v
```
