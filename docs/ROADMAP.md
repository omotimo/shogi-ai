# ShogiAI 開発ロードマップ

フルスクラッチ将棋 AI エンジン **ShogiAI** の技術マイルストーンと今後の改善計画です。  
最新のベンチマーク推移は [Live Dashboard](https://omotimo.github.io/shogi-ai/) で確認できます。

---

## 現在の到達点（`v0.2.0`）

| 指標 | 実測値 |
|---|---|
| 探索速度（4スレッド Lazy SMP） | **2.5–3.5M NPS**（初期 Python 実装比 約 150 倍） |
| 戦術スイート / 静的 Elo | `14/18`（NNUE 最高 `15/18`）/ **`1382 Elo`** |
| 対旧 `v6` SPRT（Mate-3 + 高速合法手生成） | **`+96 Elo`（25-14-1）** |
| NNUE 推論高速化（ARMv8.2 SDOT + Finny Table） | **`+95%`（256x2）/ `+142%`（512x2 SCReLU）** |
| Fairy-Stockfish ラダー | `FS_L20_t150` で初の **`1-1`**（50%） |
| テスト・CI | **39/39 passed**（GitHub Actions Linux `gcc` + macOS `clang`） |

---

## マイルストーン

### Phase 1: NNUE 本番昇格 & 探索アルゴリズム深化（目標: 推定 2,600–2,900 Elo）
- [x] Split-64 ビットボード（`bb_lo/bb_hi` + `ctzll`）と Mate-3 高速詰ソルバ
- [x] 遅延 NNUE アキュムレータ・Finny Table・ARMv8.2 SDOT 4行タイル化
- [x] QAT（Straight-Through Estimator）＋残差クランプによる量子化誤差低減（`364 cp → 16 cp`）
- [x] 対局間ホットリロード型 Floodgate スーパーバイザー（`deploy/champion.json`）
- [ ] Static Exchange Evaluation (SEE) による駒取り枝刈り・並び替え
- [ ] ProbCut・2-ply Continuation History・Null Move Verification
- [ ] SPRT で手作り評価を上回る NNUE 重みの本番昇格

### Phase 2: 大規模教師データ & `512x2 SCReLU` 学習（目標: 推定 3,100–3,500 Elo）
- [ ] Floodgate 高レート公開棋譜の拡充（5,000–10,000+ 局）と静穏局面フィルタ最適化
- [ ] ストリーミング DataLoader による数百万〜数千万局面学習
- [ ] `HalfKP 512x2-32-32` + `SCReLU` + 学習時ソフトクランプの本番適用
- [ ] 序盤定跡（`data/book.json`）のさらなる拡充（5,000+ 局面）

### Phase 3: クラウド GPU スケール（目標: 推定 3,500–4,000+ Elo）
- [ ] Google Colab Pro / クラウド GPU（A100 / L4）での大規模反復蒸留学習
- [ ] 校正済み外部 USI エンジン群による多段 Elo アンカー精度向上
