# 復旧メモ（Mint スプライトスタッキング）

2026年12月時点のまとめです。PC が壊れて、GitHub にプッシュしていなかったデータが失われました。
新しい PC（12/27 以降に届く予定）で作業を再開するときは、このメモを上から順に進めてください。
Claude Code に頼む場合は「RECOVERY.md を読んで、復旧を手伝って」と伝えれば始められます。

---

## 1. どこに何が残っているか

GitHub リポジトリ `mint-break/jenkins-test` に、次の 2 つのブランチがあります。

### ブランチ `ccr-4978becd-tmdtbb`（素材づくり）
クラウド上の Claude Code で作ったもの。すべてプッシュ済みで、失われたものはありません。

| 場所 | 中身 |
|---|---|
| `input/views_apose.png` | 元の 4 方向（正面・横・背面・上）の絵 |
| `tools/sprite_stack/body3d/` | 素材を作る Python のスクリプト一式 |
| `output/body3d/` | 書き出した素材（胴体 64 層、顔、葉、手足、しっぽ） |
| `output/body3d/character_config.json` | 全パーツの描画順（200 件、描画 1152 回） |
| `output/body3d/Unity/` | Unity 用スクリプト・シェーダーの元の版（Built-in 用）と README |
| `output/body3d/Preview/` | 比較画像、回転 GIF |
| `output/body3d/index.html` | ブラウザで回せるプレビューページ |

### ブランチ `feature/mint-sprite-stack-urp`（Unity プロジェクト）
PC 上の Claude Code が 2026/11/26 15:33 にプッシュしたもの。**Unity で開くのはこちらです。**

- Unity 6.3（**6000.3.11f1**）にアップグレード済み
- URP 17.3.0 に切り替え済み（`Assets/Settings/URP_Asset`）
- `Assets/MintCharacter/` に全パーツの素材とスクリプトを取り込み済み（テクスチャの取り込み設定も済み）
- `Assets/MintCharacter/Shaders/SpriteStackLit.shader`：URP 向けに書き直したシェーダー
  （胴体の補間でふちが白っぽくなる不具合の修正入り）
- `Assets/MintCharacter/MintCharacterTest.unity`：テスト用のシーン
- `Packages/manifest.json` に `com.unity.pipeline`（Unity CLI からエディタを操作するためのパッケージ）入り

### 失われたもの
- 2026/11/26 15:33 より後に PC で作業して、プッシュしていなかった変更
- PC に入れていたツール（下の手順 3 で入れ直せます）

### claude.ai 上のページ（本人のアカウントで見られます）
- プレビューページ：https://claude.ai/artifact/MMbSEt3fbSgUKsQLE84ibZ
- データの流れの図解：https://claude.ai/artifact/Wg4HoyEyE5wpbhcrSS41Au
- これまでのやり取りのまとめ：https://claude.ai/artifact/MjSgbMCBFMEZJ8eFRArGmf

---

## 2. 新しい PC に入れるもの

1. **Unity Hub**、そこから Unity **6000.3.11f1** を入れる
   （バージョンを合わせると、プロジェクトの変換が起きません）
2. **Git**
3. **Claude のデスクトップアプリ**（中の Claude Code を使います）

## 3. プロジェクトを戻す

PowerShell で、好きな場所（例：`D:\UnityProject`）に移動してから実行します。

```powershell
git clone https://github.com/mint-break/jenkins-test.git
cd jenkins-test
git checkout feature/mint-sprite-stack-urp
```

Unity Hub の「追加」からこのフォルダを開きます。パッケージは自動で入るので、最初は少し時間がかかります。

### もしコンソールにこのエラーが出たら
```
Assets\TextMesh Pro\Examples & Extras\Scripts\VertexZoom.cs ... error CS0029
```
TextMesh Pro のサンプルが新しい Unity に対応していないためです。
`Assets/TextMesh Pro/Examples & Extras` フォルダだけを削除すれば消えます（`TextMesh Pro` フォルダ全体は消さない）。
エラーが残っているとエディタがセーフモードになり、Unity CLI からつながりません。

## 4. Claude Code と Unity をつなぐ

1. **Unity 公式プラグインを入れる**（Claude Code に 1 行ずつ入力）
   ```
   /plugin marketplace add Unity-Technologies/unity-agent-plugin
   /plugin install unity@unity-agent-plugin
   ```
   うまくいかなければ https://claude.com/plugins/unity の「Install in Claude Code」から。
2. **Unity CLI を入れる**（PowerShell）
   ```powershell
   irm https://unity.com/install.ps1 | iex
   ```
   PowerShell を開き直して `unity --version` で確認。古いと言われたら `unity self-update`。
3. **エディタ操作用のスキルを入れる**
   ```powershell
   unity skill install claude-code --skill unity-pipeline
   ```
   （クライアント名は `claude` ではなく `claude-code`）
4. **接続を確認**（Unity エディタでプロジェクトを開いた状態で、プロジェクトのフォルダから）
   ```powershell
   unity status
   ```
   「ready」と出れば完了。エラーなら Unity エディタのウィンドウを一度クリックして、読み込みが終わってから再実行。

---

## 5. 復旧できたら次にやること

1. 11/26 以降に PC でやっていた作業を思い出して、必要ならやり直す
2. `MintCharacterTest.unity` を開いて、キャラクターが URP で正しく表示されるか確認する
   - yaw を 0・45・90・180・270 度に変えて見た目を確認
   - コンソールのエラー、描画回数（目安 1152 回）を確認
3. その後の候補
   - パンのパーツ（参考画像が必要）
   - 頭の幅を元の絵に合わせる調整（今は正面・背面で約 10px 細い）

## 6. 気をつけること（データの受け渡し）

- Unity のスクリプトは `character_config.json` を読みません。各パーツの `layerIndex`・`span`・`rank` は
  インスペクターに手で入れた値なので、素材を作り直したときはファイルと合っているか確認する。
- 胴体の `sdf[]` の数が `layers[]` と違うと、エラーを出さずに補間なしになる（横縞が出る）。
- Normal・NormalExt・SDF の画像は sRGB オフ。Normal を「Normal map」として取り込まない。
- `copiesPerLayer` は 8 のまま（顔の層がこれに合わせてある）。

**作業の区切りごとにコミットしてプッシュする**のを忘れずに。
