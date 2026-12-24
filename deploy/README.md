# 24時間 Floodgate 常駐デプロイガイド（PCを閉じていても参戦）

MacBook を閉じていても `sisaku1` を常時 Floodgate に参戦させるための構成一式です。  
`SIGTERM` を受け取ると**対局中の試合が終わってから安全に終了・再起動**するため、更新時にも対局を中断しません。

## おすすめ稼働先
- **Oracle Cloud Always Free (ARM / Ampere A1)**:
  - **Free Tier（無料アカウント）**: **2 OCPU / 12GB RAM**（※ 2026年6月の改定により上限変更済み。Free Tier のまま 4 OCPU で作成すると 30日トライアル終了後に上限超過で無効化・削除されるため、サーバー作成時は **2 OCPU / 12GB** を選び、`deploy/.env` の `THREADS=2` にしてください）。
  - **Pay As You Go（有料プランへアップグレード）**: 4 OCPU / 24GB 相当の無料枠も利用可能（その場合は `THREADS=4` に引き上げ可）。
- その他 Linux VPS（ConoHa / さくらVPS / Hetzner / Vultr 等）でも同様に動きます。

---

## 事前準備: GitHub へプッシュする

まだリモートリポジトリが未設定の場合は、VPS からの `git clone` や `deploy/deploy.sh` を使えるように先に GitHub へプッシュしておきます。

```bash
# 例: GitHub CLI (gh) でプライベートリポジトリを作ってプッシュ
git add -A
git commit -m "feat: add benchmark ladder, dataset pipeline, 4-way TT, and deploy files"
gh repo create shogi-ai --private --source=. --remote=origin --push
```
（ブラウザでリポジトリを作った場合は `git remote add origin https://github.com/<USER>/shogi-ai.git && git push -u origin main` を実行してください。）

---

## 方法A: systemd で直接動かす（推奨・軽量）

1. **サーバー準備（Ubuntu の場合）**:
   ```bash
   sudo apt-get update && sudo apt-get install -y python3 python3-numpy gcc make git
   sudo git clone <YOUR_REPO_URL> /opt/shogi-ai
   sudo chown -R $USER:$USER /opt/shogi-ai
   cd /opt/shogi-ai
   make build && make test
   ```
2. **設定ファイル作成**:
   ```bash
   cp deploy/.env.example deploy/.env
   vi deploy/.env   # CSA_USER, CSA_PASSWORD, THREADS, NNUE_PATH 等を編集
   ```
3. **サービス登録・起動**:
   ```bash
   sudo cp deploy/shogi-floodgate.service /etc/systemd/system/
   # User= や WorkingDirectory= が異なる場合は編集してください
   sudo systemctl daemon-reload
   sudo systemctl enable --now shogi-floodgate
   sudo journalctl -u shogi-floodgate -f
   ```
4. **安全な更新（新コード / 新NNUE反映）**:
   ```bash
   bash /opt/shogi-ai/deploy/deploy.sh
   ```
   ※ `SIGTERM` により**進行中の対局が終わってから**再起動されます（最大20分待機）。

---

## 方法B: Docker Compose で動かす

```bash
cp deploy/.env.example deploy/.env
vi deploy/.env
# Docker Compose で NNUE を使う場合は NNUE_PATH=/app/weights/halfkp_v1.nnue を指定
docker compose -f deploy/docker-compose.yml up -d --build
docker compose -f deploy/docker-compose.yml logs -f
```
対局ログ（`.csa`）は `./games/` に、NNUE 重みは `./weights/` に永続化されます。

---

## 新しい HalfKP NNUE 重みの差し替え手順
1. ローカルで SPRT 合格＆ラダー向上を確認した `halfkp_vX.nnue` をサーバーの `weights/` にコピー:
   ```bash
   scp weights/halfkp_v1.nnue ubuntu@<SERVER_IP>:/opt/shogi-ai/weights/
   ```
2. `deploy/.env` の `NNUE_PATH` を更新:
   ```ini
   NNUE_PATH=/opt/shogi-ai/weights/halfkp_v1.nnue
   ```
3. 対局終了後に自動反映するよう再起動:
   ```bash
   sudo systemctl restart shogi-floodgate
   ```
