[English](README.md) | [日本語](README.ja.md)

# Kaleidocycle Python ツールキット

`kaleidocycle` は [Kaleidocycle リポジトリ](../README.ja.md) の Python
パッケージです．Maple，Mathematica，MATLAB のコードを Python に移植し，関連論文の構成を実装しています．
数値探索，テータ関数・楕円関数による厳密解，可積分変形，剛性解析，3D プリント用の CAD モデル，
ブラウザで動く [Kaleidocycle Studio](#kaleidocycle-studio) を含みます．

N 個のヒンジを持つカライドサイクルは，従法線（binormal）`B[0], ..., B[N]`，
すなわち `R^3` の単位ヒンジベクトルを並べた形 `(N + 1, 3)` の配列で表します．
隣り合う従法線は一定の捩率角 `mu` をなし，最後の従法線は `B[N] = sign * B[0]` を満たします．
`sign = 1` のリングを *oriented*，`sign = -1` のリングを *anti-oriented* と呼び，
後者はメビウスの帯のトポロジーを持ちます．パッケージ全体で論文の記法を使います．
曲げ角 `phi` の Cayley 曲率 `kappa = 2 tan(phi/2)`，0 でない整数 `j` で番号づけたフロー
`X^(j)`，臨界円 `Gamma_{m,j}` です．

## 目次

- [インストール](#インストール)
- [クイックスタート](#クイックスタート)
- [ノートブック](#ノートブック)
- [Kaleidocycle Studio](#kaleidocycle-studio)
  - [3D print](#3d-print)
- [共有サンプル](#共有サンプル)
- [パッケージ構成](#パッケージ構成)
- [`Kaleidocycle` クラス](#kaleidocycle-クラス)
- [厳密解の構成](#厳密解の構成)
  - [テータ関数による構成](#テータ関数による構成)
  - [楕円関数による臨界族](#楕円関数による臨界族)
  - [直角円とトーラス結び目](#直角円とトーラス結び目)
- [可積分変形](#可積分変形)
- [解析](#解析)
  - [レポートと臨界点](#レポートと臨界点)
  - [可動性](#可動性)
  - [運動](#運動)
- [3Dプリント用CADモデル](#3dプリント用cadモデル)
  - [ヒンジの種類](#ヒンジの種類)
  - [接触チェック](#接触チェック)
- [開発](#開発)
- [その他のドキュメント](#その他のドキュメント)
- [参考文献](#参考文献)

## インストール

Python 3.11 以上が必要です．このディレクトリで次を実行します．

```bash
python -m pip install -e ".[dev]"
```

[uv](https://docs.astral.sh/uv/) を使う場合は次のとおりです．

```bash
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[dev]"
```

zsh が角括弧をグロブとして解釈しないよう，extras は引用符で囲んでください．

| Extra | 追加されるもの |
| --- | --- |
| `dev` | pytest，Ruff，JupyterLab（ipywidgets，ipympl） |
| `cad` | build123d．[3D プリント用 CAD モデル](#3dプリント用cadモデル)に必要 |

テストは `pytest` で実行します（[開発](#開発)を参照）．

## クイックスタート

```python
import numpy as np

from kaleidocycle import Kaleidocycle, critical_circle

# ヒンジ 7 個の anti-oriented なリングのうち，捩率角が最小のもの．
kc = Kaleidocycle.minimise(7, sign=-1, seed=42)
print(kc.torsion_angle, kc.self_linking)  # 1.2709...（mu_7）と 1.5
print(kc.report())                        # 不変量，ハミルトニアン，残差
kc.plot()

# 同じリングの厳密解．主臨界円 Gamma_{3,1} の点．
exact = Kaleidocycle(critical_circle(7, 3, 1).configuration(0.3).binormals, -1)

# 第 1 mKdV フロー X^(1) による運動と，組み込みサンプルの JSON への保存．
motion = exact.flow(1, np.linspace(0.0, 5.0, 101))
Kaleidocycle.sample("classic_k6_right_angle").save("classic_k6.json")
```

ノートブックでは `%matplotlib widget` を使うと 3D プロットを回転できます．

## ノートブック

対話的な例は [`notebooks/`](notebooks/) にあります．3D の操作には `%matplotlib widget`
を使い，ノートブックのカーネルがこのプロジェクトの環境を指していることを確認してください．

| ノートブック | 内容 |
| --- | --- |
| [`FindKaleidocycles`](notebooks/FindKaleidocycles.ipynb) | 最小化，複数のシードからの探索，拘束の下での臨界点． |
| [`ExplicitConstructionWithTheta`](notebooks/ExplicitConstructionWithTheta.ipynb) | 歴史的なテータ関数による構成と，臨界円との比較． |
| [`AlternatingTwistedK6`](notebooks/AlternatingTwistedK6.ipynb) | 隣り合う辺の余弦が `−cos α` と `cos α` を交互にとる，ねじれた紙のリンクからなる K6．明示的な構成と数値解を求め，3 回対称性を確かめます． |
| [`IntegrableDeformations`](notebooks/IntegrableDeformations.ipynb) | 正の mKdV 階層，そのスペクトル・ハミルトニアンと持ち上げ，反周期的な sine–Gordon フロー，保存量の数値的な確認． |
| [`IntegrableTheorems`](notebooks/IntegrableTheorems.ipynb) | 論文 *Integrable deformations of Kaleidocycles* の定理 A–D を対話的にたどります．次元の数え上げと階数の低下，可換なフロー，QRT 曲線とフローの比例定数，楕円関数族の捩率の指数と臨界円の完全な一覧，大域的最小解，近くのファイバーと 6 ヒンジの円，連続極限． |
| [`SelfCrossing`](notebooks/SelfCrossing.ipynb) | 第 1 mKdV フローで K12 が自己交差することの精度保証付きの証明．静的な診断と，時刻スライダー付きの 3D 表示． |
| [`LocalDoF`](notebooks/LocalDoF.ipynb) | 可動性，自己応力とその応力形式，数値接続で追跡する有限運動． |
| [`Animation`](notebooks/Animation.ipynb) | フローに沿った運動．フレーム，不変量，位置合わせした頂点の軌跡，アニメーション，曲率の時空図． |
| [`CADModelGeneration`](notebooks/CADModelGeneration.ipynb) | オプションの `build123d` による，3D プリント用のねじれ板（twisted plate）リンクのパラメトリック CAD 出力（`.stl`，`.step`，`.3mf`）．パラメータのセルで，リング（`N`，符号，最小解・臨界円・サンプルのいずれか）と印刷用の寸法を選べます． |

## Kaleidocycle Studio

インストールしたパッケージから `python -m kaleidocycle.web` を実行すると，
同梱の Studio がブラウザで開きます．組み込み例の読込み・コメントの数式表示・JSON の保存はオフラインでも利用できます．
起動時には捩率が最小の反向き K9 を **Twisted ribbon** で表示します．この模型では正の mKdV フローと負の sine–Gordon フローの両方を選べます．例を選んだときや Model lab で模型を生成したときに，模型の大きさ，辺の間隔，ヒンジの折れ角に合わせて帯幅が決まります．**Motion → Appearance → Ribbon half-width** で手動調整でき，再生中はその幅を保ちます．

**Browse examples** と **Model lab** は同じ模型選択画面のタブです．作例名を押すと保存済みの模型を開きます．
**Customise** がある作例では，その族のパラメータを Model lab に引き継ぎ，中心線を確認しながら値を変えられます．
臨界円の `N, m, j` はスライダーまたは左右の − と ＋ で指定します．`N ≥ 7` で `m = 3` にすると，主族の `j = 1` に決まります．
**Generate model** で生成した模型に切り替わります．Esc で閉じると表示中の模型を保ちます．

**Motion** 上部の **Interactive geometry** で捩率や臨界円上の位相を変えられます．
作例や生成した模型の鏡像は **Mirror**（`M`）で表示します．
**Drag vertices** をオフにすると白い頂点が隠れ，頂点を動かさずに視点を回転できます．タッチ端末では初めはオフです．
**Return to start**（`R`）で再生を止めて開始姿勢に戻ります．最初は読み込んだ模型の姿勢です．
**Set as start** は再生を止め，現在の姿勢を新しい開始姿勢（`t = 0`）にします．
**Restore previous start** で表示中の形を変えずに，一つ前の開始姿勢とそこからの経過時間を復元できます．
位相を指定したリンクでは，その位相が開始姿勢になります．作例の保存時の姿勢に戻すには，作例一覧で **Reload** を押します．
編集で臨界円から離れると位相欄に **Off circle** と表示されます．
μ と位相は表示値をクリックして `pi/2` や `1/4` と入力できます．
**Undo / Redo**（⌘ または Ctrl と Z，やり直しには Shift を追加）は，ドラッグや一続きの再生を一手として，最大48手を記録します．

**Browse examples → Guided examples** から，フローの独立性，自己交差，エネルギー最小と自由度，連続極限の4題を試せます．**Exit & restore** で元の画面に戻ります．
3D 模型，**Curvature**，**Phase plane** のいずれかで頂点を選ぶと，再生中も同じ頂点を追えます．
**Pin A** は開始姿勢や時計を変えずに比較用の姿勢を固定します．広い画面では **Split** で左右を同じ視点から比較できます．
**Trace** を開くと最大500標本を記録し，グラフをなぞって姿勢を呼び出せます．**κ · X(1) vs X(2)** は同じ姿勢から出発した二つのフローを比較します．**CSV** で測定値を保存できます．

`F` で発表表示に切り替え，⇩ で解析図や Trace を添えた PNG や動画を書き出せます．
**Share**（⧉）では模型へのリンク，Python で読める姿勢 JSON，カメラや解析画面も含むシーン JSON を選べます．
リンクを開くと編集前の模型に戻る場合は，**Save current pose** で編集後の姿勢を保存してください．Trace の記録はシーンに含まれないため，別途 CSV で保存します．

**Flow X(j)** では，Python パッケージと同じく添字でフローを選びます．mKdV 階層 `X(1), …, X(N)` と，
`generic_k8_nonoriented` のような anti-oriented なリングでは負の階層 `X(−1), …, X(−N)` を選べます．
`X(−1)` が半離散 sine–Gordon 流です．臨界円は `critical_circle(N, m, j)` と同じく `3 ≤ m ≤ N − 3` の
`Γ(N, m, j)` で表し，位相は回転数で測ります．
3D ビューの再生バーでは左から順に，時間の向きの反転（`B`），再生と一時停止（`Space`），1ステップ（`.`）を操作できます．
フローを選ぶ欄の隣にあるスライダーで速度を 1/128× から 32× まで調節し，倍率を押すと 1× に戻せます．
ⓘ を押すと選んだフローの説明と数値計算上の注意が表示されます．
**Analysis → Shape optimisation** では，今の形から曲げエネルギー E₁，第2ハミルトニアン E₂，または共通捩率角 μ を局所的に最小化・最大化できます．
E₁ は **Bending at fixed μ** と **Bending with variable μ** を選べます．後者では μ も変数に含めて設計空間を探索します．各ステップの形と目的関数の推移を同時に表示し，一時停止・再開・開始時の形への復元ができます．

3D ビュー左下の **Configuration space** で，捩率を固定した配位空間の図を開閉できます．広いデスクトップ画面では初めから表示され，携帯画面ではタップして開きます．**Run flow** 中は点が模型の現在の配位を示し，その軌跡が図に残ります．図上をクリックすると，再生が一時停止し，捩率を保ったままその配位に移ります．図にフォーカスして矢印キーでも移動でき，Shift を押すと刻みが大きくなります．

- **楕円臨界円**では厳密解の位相を一周できます．高次元の特異ファイバー内にある臨界軌道は，その旨を添えて表示します．正則な K7 で第1流の周期を確認できたときは，二つの連結成分を円として並べ，同じ捩率のままどちらの成分も選べます．
- **K8 の最小捩率近傍**では，対辺を同一視した周期セルでトーラスを表示します．セルはトーラスを複数回覆う場合があります．**直角 K8 の鞍点**では，臨界軌道 `v = 0` に沿って交わる二つの局所曲面を切り替えられます．
- ほかの正則な1・2次元ファイバーは，局所座標の区間または正方形で表示します．選んだ配位の閉条件を検証し，流れが表示範囲を出ると座標の中心を移します．**Recentre here** を押すと，クリックした配位を中心に続きを探索できます．孤立した配位は点で表し，3次元以上の正則なファイバーには次元を，特異点で局所構造を判定できない場合には得られた階数情報を表示します．

**Mobility** は捩率を固定し剛体運動を除いた自由度，**Flow directions** は現在の配位で第1・第2 mKdV 流が張る空間の次元です．**Measurement details** を開くと，線形化した拘束のもとでの自由度と拘束ヤコビアンの階数も確認できます．臨界配位では，線形化した自由度が実際の自由度を上回ることがあります．

二つの成分を持つ K7 と最小捩率近傍の K8 トーラスは **Browse examples** から開けます．配位は図上をクリックして選び，捩率を変えたいときは **Motion → Interactive geometry → Torsion angle μ** を使います．

3D ビュー左下の **Analysis** ボタンで解析を開くと，サイドバーの **Motion** で模型を操作しながら結果を確認できます．サイドバーの **Analysis** タブからも同じ解析を開け，選択や設定は共有されます．サイドバーでは7項目を一覧から選べます．狭い画面や3Dビュー内では **Analysis view** メニューで切り替えます．**Overview → Curvature** の棒にポインタを重ねるか，タップすると，対応する頂点が3D模型で強調され，現在の曲率と開始姿勢での曲率を比較できます．グラフにフォーカスして左右矢印キーでも選べます．数式や理論的背景は **Theory notes** をオンにすると読めます．

- **Critical circles** は，正則なリングの捩率臨界円の完全な一覧を図示します．巻き数 `3 ≤ m ≤ N − 3` と閉じ指数 `1 ≤ j < min(m, N − m)/2` ごとに円が一つあり，現在のヒンジ数については巻き数に対して，`N = 6, …, 24` についてはヒンジ数に対して捩率角を並べます．印にポインタを重ねると母数，ヘッセ行列の慣性指数，臨界点の型が表示され，クリックするとその円を読み込みます．
- **Hessian modes** では，楕円臨界円上の捩率 Hessian を数値計算し，理論上の指数と比較して，各固有モードでヒンジが傾く向きを確認できます．
- **Axis & braid** では，楕円臨界円の保存軸，円筒座標，軸方向のブレイド図と交差符号和を表示します．**Screw monodromy at fixed k** では，楕円母数を保って試行捩率を変え，回転角の傾きと軸方向変位の関係を確かめられます．**Pairing ⟨V, A⟩** は，軸ベクトルと中心線のベクトル面積の内積がちょうど `N` になることを示します．自己絡み数・交差符号は Studio の規約で表示します．
- **Continuum limit** で **Compare current branch** を押すと，表示中の楕円枝と位相を使い，四つのヒンジ数で総捩率，曲率，中心線を滑らかな極限と比較します．鏡像では鋭角側の代表を使い，直角端点ではヒンジを一つ増やした模型から比較します．**Choose another branch** で別の枝も指定できます．
- **Commuting flows** では，同じ配置から二つの流を逆順に合成し，終点の差とスペクトル保存量の誤差を比較できます．**Flow constants** の表は，各流の `X(1)` 方向の成分を臨界リングでの理論値 `β(j)`（`X(j) = β(j) X(1)`）と並べ，横断成分の相対的な大きさを示します．臨界円上では横断成分が消え，一般のリングでは 1 程度になります．

**[Kaleidocycle Studio をブラウザで開く](https://shizuo-kaji.github.io/Kaleidocycle/)**

[`web/`](web/) には，可積分階層によるアニメーションと，閉じた定捩率カライドサイクルの拘束付き編集のための
three.js スタジオがあります．Model lab では楕円関数の臨界円，直角円，トーラス結び目のリングを
ブラウザ上で厳密に構成できます．**Analysis → Overview** の **Closing Θ(k)** は，初めに現在の模型の楕円枝を表示します．別の枝を調べるときや楕円枝が特定できない模型では，**Branch → Model lab preview** を選べます．グラフの上で `N, m, j` を変えると，Model lab にも反映されます．**Spectrum** は閉じ欠損 `D(ν)` を試行捩率角 `ν` の関数として描きます．閉じたリングは `ν = μ` での4位以上の零点にあたり，どの流もこの曲線全体を保つので，再生中は初期配置の曲線と重なったままです．

### 3D print

**3D print** は Studio に表示中のモデルを使います．Model lab で選んだ任意のリンク数・巻き数・閉条件のモデルや，読み込んだファイル，編集した形も試せます．ビューの選択欄または `P` で表示を切り替えられます．
画面上部で造形方法を一度だけ選びます．組み上げて印刷する **Print in place** には **FDM** と **SLS**，印刷後に組み立てる **Separate parts** には **Pins** と **Snap-in** があります．下線のある欄にマウスを合わせるか，タップすると調整方法が表示されます．

初期選択の **FDM** は Bambu Lab P2S（ベッド 256 mm，ノズル 0.4 mm，PLA Basic，積層 0.20 mm）を想定しています．3MF には形状と配置が入ります．機種やサポートはスライサーで設定してください．

**Edge length** は隣り合うヒンジ軸の間隔，**Hinge length** は軸に沿った帯の全幅です．Ribbon ではヒンジ長を 15〜60 mm（初期値 20 mm）で指定できます．帯を広げると軸受けの支点が離れ，横方向のガタが減ります．数値の編集中もプレビューは変わりません．Enter を押すか入力欄から移動すると変更が反映されます．Esc で元の値に戻せます．**Fits 1 plate** は書き出す向きで本体が 1 枚に収まることを示します．P2S では高さも判定します．サポートとブリムの余白はスライサーで確認してください．SLS の表示は 256 mm 立方を目安にしています．

**Browse examples → 3D print** は P2S でスライスを確認した 9 例です．主円 Γ(3, 1) の K6・K7・K8・K9・K10・K12 に加え，K20 の Γ(4, 1)・Γ(5, 2) と K24 の Γ(6, 1) を収録しました．選ぶとモデルと作例の寸法（ヒンジ長 16.8 mm，関節の隙間 0.40 mm）が読み込まれます．**Defaults** でモデルを保ったまま初期寸法に戻せます．表示値は本体外寸とサポート込みの推定重量です．**Customise** から Model lab でパラメータを変更できます．

- **Ribbon** は，元の中心線に沿う厚さ 2.7 mm のねじれ帯と短いヒンジで構成します．全てのヒンジを両端で支えます．造形面に対して傾きの小さい軸には両側から向かい合う円錐を，大きい軸には直径 6.12 mm の通し軸を使います．通し軸の下側には細い腕を設け，軸受けの下に付くサポートを左右から取り除けるようにしています．初期辺長は 34 mm（印刷例の K24 は 29 mm），関節の隙間は 0.35 mm です．通常はビルドプレートからの Snug サポートを使い，K20 の Γ(5, 2) には Tree を使います．モデルごとの設定は **Link design** の下にあるサポート欄を開いて確認してください．
- **Open frame**（枠），**Diamonds**（菱形の開口 3 個），**Captive ring**（飾り輪付き）も Ribbon と同じヒンジで，サポートを使って一体造形します．デザインを切り替えてもモデルと寸法は保たれます．プレビューで金色に見える飾り輪は，帯の中央のレールに通した状態で印刷されます．輪の外径は最大 12 mm，半径方向の隙間は 0.70 mm で，**Joint clearance** とは独立です．各姿勢で輪が溝の端から端まで滑る範囲の干渉を検査します．傾きと横ずれは対象外です．K9・K12 の Γ(3, 1) の飾り輪には Snug のしきい値 22°，上面の接触層間隔 0.25 mm を使います．溝にサポートが入る場合があるので，試験片で取り除いて輪が動くことを確認してください．
- **Limited support access** は，プレートから飾り輪の下へサポートを伸ばせる空間が狭いことを示します．輪の底の検査点がすべて遮られる場合は，別の向きも試します．試験片にはサポートを付けにくい輪を優先して含めます．本体と試験片でプレートからの高さが変わる場合があるので，両方の造形経路をスライサーで確認してください．
- **Support-free** はサポートとブリムをオフにします．空間型は脚とアーチを各リンクに組み込み，辺長 56 mm，隙間 0.40 mm から始めます．直角円 Γ(N/2, 1) では最も近い平面位相を使い，初期辺長は 32 mm です．
- 臨界円では **Optimise phase** が同じ円の中で造形位相と向きを探索し，24 位相で全リンク対の隙間を調べます．オフにすると現在の形を保ち，造形方向だけを探索します．既知の臨界円上にないモデルもこの方法を使います．**Current pose only** はその姿勢での隙間だけを確認したことを表します．**Bed view** で造形姿勢を表示し，**Recalculate** で現在の位相も含めて再探索します．**Bed side** は使用可能な正方形の一辺です．サポートなどの余白は別に確保してください．一体造形の候補が見つからない場合は，同じモデルで **Pins** または **Snap-in** を試してください．
- **Test joints · 3MF** は造形姿勢の連続 3 リンク（Support-free の平面型では短い試験片 2 組）です．部品を分割せず，向きと倍率を保ってスライスし，関節内にサポートが入っていないか確認してください．冷却後にサポートを取り除き，関節が抜けずに回るかを試します．ガタが残る場合は **Joint clearance** を 0.05 mm 小さくして試験片で確認します．清掃後も動きが固い場合や融着する場合は 0.05 mm 大きくします．
- Bambu Studio の P2S 用設定で，Ribbon はライブラリの 9 種を，作例の寸法とヒンジ長 20 mm・隙間 0.35 mm の両方で試験片とともにスライスしました．後者の K7 では試験片に限り初層高さを 0.10 mm にします．Open frame・Diamonds・Captive ring は K9 と K12 の Γ(3, 1) で同じ 2 通りの寸法を確認しました．Captive ring は作例の寸法で K9 Γ(6, 1)，K10 Γ(3, 1)，K20 Γ(4, 1) も確認しました．実機の造形，サポートの除去，反転動作は未確認です．

**Pins**・**Snap-in**・**SLS** では，板のデザインを **Solid plate**（ねじれ板），**Open frame**（枠），**Diamonds**（菱形の開口），
**Captive ring**（各板のスリットに輪を通したもの）から選びます．

- **Pins** と **Snap-in** は [`cad.py`](src/kaleidocycle/cad.py) のピン式と円錐式です．**Parts on plate · 3MF** で部品を並べて出力し，印刷後に組み立てます．256 mm のベッドに収まらない場合は，プレート番号を選んで 1 枚ずつ保存します．
- **Pins** でピンが抜けるときは **Pin hold**，ピンに対して横にがたつくときは **Pin turn**，軸方向に動くときは **Knuckle gap** を小さくします．**Snap-in** で組立後にがたつく場合も **Knuckle gap** を小さくします．**Snap gap** は組み立てるときにソケットがたわむための隙間です．
- **SLS** は粉末焼結向けの試作です．隣のリンクの筒の中を軸が通り，両端で抜け止めになります．**Joint test · 3MF** で2リンクの試験片を出力できます．**Joint clearance** の初期値は半径方向・軸方向ともに 0.7 mm です．[Formlabs の SLS 設計資料](https://formlabs.com/white-papers/fuse-series-sls-design-guide/)も参考に，装置と材料に合わせて隙間と粉抜きを確認してください．実機での造形は未検証です．
- SLS の一体造形では **Assembled ring · 3MF** または **Assembly · STL** で現在の姿勢のまま出力します．軸の整列とヒンジ内部を含む全リンク対の隙間を検査し，不足時は出力を止めます．幅を狭くする，辺長を延ばす，位相を変えるなどして調整できます．運動中の接触は別に **Check contacts** で検査します．

### ソースから Studio を起動する

HTTP で配信すると，組み込みメニューはノートブックが `load_sample()` で読むのと同じ
`data/kaleidocycles/` の JSON ファイルを読み込みます．

ローカルで動かすには，次を実行してから <http://localhost:8000/web/> を開きます．

```bash
python -m http.server 8000   # このディレクトリで実行
```

`web/index.html` を直接開いても動きます．ブラウザは `file://` のページから隣の JSON
ファイルを読み込めないため，その場合は生成済みの静的なフォールバックを使います．

組み込みメニューで **Self-crossing K12 · first mKdV flow** を選ぶと，接触直前の反例
（`counterexample_k12_self_crossing`）を読み込めます．証明に使う 10 進数の入力は
[`data/counterexamples/`](data/counterexamples/README.md) に，証明と対話的な診断は
`notebooks/SelfCrossing.ipynb` にあります．共有サンプルとオフライン用のフォールバックは
`python scripts/build_self_crossing.py` で再生成できます．

## 共有サンプル

Studio の **Browse examples** で主題を選び，族や現象の見出しを開くと，各例の中心線の縮図が並びます．
検索欄は全主題が対象で，たとえば `K12`，`N=12`，`T(2,5)` から例を探せます．

名前付きの配置は `data/kaleidocycles/` にまとめてあり，ノートブックとスタジオの両方がこのカタログを読みます．
`Kaleidocycle.sample(name)`（または `load_sample(name)`）で 1 つを読み込み，
`sample_catalogue()` でカタログ全体を取得し，`export_sample()` でノートブックの結果を
カタログに追加できます．

```python
from kaleidocycle import Kaleidocycle, export_sample

# ノートブックの結果を組み込みカタログに追加する．
ring = Kaleidocycle.random(
    15,
    sign=-1,
    seed=3,
    name="my_named_sample",
    comment=r"反周期的なヒンジは $B_{n+15}=-B_n$ を満たす．",
    metadata={"kind": "generic", "non_critical": True},
)
export_sample(ring)
```

サンプルの説明は `ring.comment` で読めます．JSON の最上位の `comment` は
`Kaleidocycle.load()` と `save()`（`import_json()` と `export_json()`）で保存・復元されます．
Studio は `$…$` や `$$…$$` で囲んだ数式をオフラインでも表示します．
**Edit example comment** で説明を編集し，**Save pose** で保存します．

`save()` は `Kaleidocycle.name` を，名前がなければファイル名を，最上位の `name` として書き出します．
サンプルを追加・変更したら `python scripts/build_web_samples.py` を実行し，`catalog.json` と，
ファイルを直接開くときだけ使う生成済みのフォールバックを更新してください．厳密解の注目サンプルは
`python scripts/build_featured_samples.py` で再生成します
（[直角円とトーラス結び目](#直角円とトーラス結び目)を参照）．

## パッケージ構成

モジュールはすべて `src/kaleidocycle/` にあり，公開している名前はすべてパッケージの最上位からも使えます．
可積分変形の関数は [API リファレンス](api.md)（英語）に表でまとめています．

- [`constraints.py`](src/kaleidocycle/constraints.py): 閉じたリングの `2N + 3` 本の 2 次方程式
  （従法線の単位長，定捩率，閉条件），その厳密なヤコビ行列と定数のヘッセ行列，Gauss–Newton 法による射影，
  閉じたランダムなリング．ほかのモジュールはすべてこの一つの拘束写像を使います．
- [`geometry.py`](src/kaleidocycle/geometry.py): `Kaleidocycle` クラス，従法線・接ベクトル・頂点の
  相互変換，ツイスト，ライズ，自己絡み数．
- [`integrable.py`](src/kaleidocycle/integrable.py): 曲率座標，離散 Frenet 方程式による再構成，
  階層のベクトル場 `X^(j)`（正の mKdV 階層と，`sign = -1` での負の階層．`X^(-1)` が sine–Gordon 流），
  両立する持ち上げ，twisted Floquet ハミルトニアン，Poisson 作用素，時間積分．
- [`stationary.py`](src/kaleidocycle/stationary.py): 定常漸化式
  `D[n] (kappa[n-1] + kappa[n+1]) = lambda kappa[n]` を一つにまとめた `Stationary`．
  その残差と不変量，Lax ベクトル，比例するフローの定数 `beta[j]`，鎖の軸と軸まわりの角度，Jacobi 作用素．
- [`elliptic.py`](src/kaleidocycle/elliptic.py): Jacobi の楕円関数による捩率臨界族
  `kappa_n = A cn(omega + n delta; k)`，閉じる母数，主族と最小捩率 `mu_N`，直角円，
  臨界円 `Gamma_{m,j}` の完全な一覧，捩率のヘッセ行列（指数定理），連続極限の定数．
- [`holonomy.py`](src/kaleidocycle/holonomy.py): スペクトル条件としての閉条件．ねじれホロノミー，
  閉じ欠損とその零点の位数，ベクトル面積，ホロノミーの軸が生成するフロー．
- [`line_complex.py`](src/kaleidocycle/line_complex.py): 臨界リングの高さベクトル，ヒンジ直線が属する
  線形線叢，自己応力．
- [`examples.py`](src/kaleidocycle/examples.py): 明示的なリング．トーラス結び目のリングと，
  鏡映対称な 9 ヒンジ・11 ヒンジの例．
- [`solvers.py`](src/kaleidocycle/solvers.py): `minimise`，複数のシードからの `search`，
  停留性の判定 `stationarity`，Lagrange 系の Newton 法で鞍点にも収束する `critical_point`．
- [`rigidity.py`](src/kaleidocycle/rigidity.py): `mobility`（運動，自己応力とその応力形式）と，
  予測子・修正子法で有限運動を数値接続する `follow`．
- [`animation.py`](src/kaleidocycle/animation.py): `Motion`．時刻，不変量，位置合わせ，
  アニメーションを備えたリングの列．
- [`visualization.py`](src/kaleidocycle/visualization.py): リングと運動に共通の `plot`
  （帯，四面体，中心線，従法線），`animate`，展開図 `paper_model`．
- [`theta.py`](src/kaleidocycle/theta.py): 歴史的なテータ関数による構成（サブモジュールとしてのみ提供．
  臨界円は厳密に与えられます）．
- [`transform.py`](src/kaleidocycle/transform.py): 鏡映双対と逆順．
- [`collisions.py`](src/kaleidocycle/collisions.py)，
  [`collision_certificate.py`](src/kaleidocycle/collision_certificate.py)，
  [`collision_visualization.py`](src/kaleidocycle/collision_visualization.py):
  第 1 mKdV フローでの K12 の自己交差，その区間演算による証明と図．
- [`cad.py`](src/kaleidocycle/cad.py): オプションの `build123d` による，一体造形（print-in-place）
  できるねじれ板リンクと組立体のパラメトリック 3D CAD 生成．
  [`cad_check.py`](src/kaleidocycle/cad_check.py) は部品の接触を検査します．
- [`io.py`](src/kaleidocycle/io.py)，[`samples.py`](src/kaleidocycle/samples.py)，
  [`report.py`](src/kaleidocycle/report.py): JSON と CSV のファイル，共有サンプルのカタログ，
  テキストのレポート．

## `Kaleidocycle` クラス

`Kaleidocycle` は変更できない閉じたリングです．構成時に閉条件，定捩率，正則性（平行な従法線と
カスプがないこと）を検査します．近くのデータは `Constraints(sign).project` で閉じたリングに移せます．

| コンストラクタ | リング |
| --- | --- |
| `Kaleidocycle(binormals, sign)` | 形 `(N + 1, 3)` の配列から．`from_binormals` は符号を推定します． |
| `from_vertices(vertices)`，`from_curvatures(kappa, mu, sign=)` | 中心線から，または曲率と捩率角から． |
| `random(n, sign=, torsion_angle=None, half_twists=None, seed=None)` | 摂動したねじれ円を射影して得る一般のリング． |
| `minimise(n, sign=, objective=None, maximise=False, seed=None, ...)` | 捩率角（既定）または `E1` の最小解． |
| `sample(name)`，`load(path)` | 組み込みサンプル，または JSON ファイル． |

| プロパティ | 意味 |
| --- | --- |
| `n`，`sign`，`binormals` | ヒンジの個数，モノドロミーの符号，従法線 `(N + 1, 3)`． |
| `tangents`，`normals`，`vertices` | フレームと中心線（`vertices[0] = 0`，辺の長さは 1）． |
| `curvatures`，`angles`，`torsion_angle` | `kappa`，曲げ角 `phi`，`mu`． |
| `twist`，`writhe`，`self_linking` | `Tw = N mu / (2 pi)`，Gauss のライズ `Wr`，`SL = Tw + Wr`． |
| `stationary` | 曲率を，最小二乗で定めた乗数とともに `Stationary` の列とみたもの． |
| `constraints`，`framed_polygon` | 拘束写像と，再構成したフレーム． |

主族では `SL = 3/2` で，`2 SL` は帯の半ひねりの回数を数えます．メソッドは `flow(j, times)`
（`Motion` を返す），`mobility()`，`report()`，`plot()`，`save(path)`，`with_binormals()` です．

## 厳密解の構成

### テータ関数による構成

`kaleidocycle.theta` は，最初の論文のテータ関数による構成を歴史的なパラメータ付けのまま保ち，
テータ関数の導関数まで `mpmath` で厳密に評価します．得られるリングは次の節の臨界円です．

```python
from kaleidocycle.theta import solve_closure_conditions, theta_binormals

v, r, y = solve_closure_conditions(7, 3)
binormals = theta_binormals(v, 0.0, r, y, 7)  # Gamma_{3,1} のリング
```

### 楕円関数による臨界族

捩率の臨界配置は，整数の巻き数 `m` を持つ Jacobi の楕円関数族です．各族は明示的な母数で閉じ，
`m = 3` の主族は anti-oriented なリングの捩率角の大域的最小値 `mu_N` を実現します．

```python
from kaleidocycle import (
    continuum_constants,
    critical_circle,
    principal_family,
    torsion_hessian,
)

family = principal_family(9)          # m = 3，閉じる母数 k_9
print(family.torsion_angle)           # mu_9 = 0.945665469...
ring = family.configuration(0.3)      # 閉じた anti-oriented リング，従法線 10 本

# 指数定理: 回転を除いた Hess(mu) の慣性指数は (N-m-3, m-3, 1)．
for level in (1, 2):
    saddle = critical_circle(13, 5, level)
    binormals = saddle.configuration().binormals
    print(torsion_hessian(binormals, sign=saddle.sign).inertia)

print(continuum_constants())          # (k_inf, C_inf) = (0.63092..., 8.09349...)
```

正則な臨界点はこれらの族で尽くされます．`N >= 7` のとき，正則で閉じた捩率臨界配置は，
`3 <= m <= N - 3`，`1 <= j < min(m, N - m) / 2` を満たす臨界円 `Gamma_{m,j}`（モノドロミーの符号は
`(-1)^m`）にちょうど一致します．正則な極小は `Gamma_{3,1}` だけ，正則な極大はその鏡像
`Gamma_{N-3,1}` だけです．`critical_circles(N)` がこの一覧を返します．

```python
from kaleidocycle import critical_circle, critical_circles

for circle in critical_circles(11, sign=-1):
    # m，j，鋭角／直角／鈍角，捩率角，ヘッセ行列の慣性指数 (N-m-3, m-3, 1)
    print(circle.winding, circle.level, circle.kind,
          circle.torsion_angle, circle.inertia)

# 臨界リングの上では，すべてのフローが第一 mKdV フローの定数倍になる:
# X^(j) = beta[j] X^(1)，母関数は (1 - 2 lambda t + (lambda^2 + 4 (J - 1)) t^2)^(-1/2)．
print(critical_circle(11, 4, 1).stationary(0.3).beta(4))
```

ヒンジが 6 個のとき，一覧は古典的なカライドサイクル `Gamma_{3,1}` だけで，これが anti-oriented な
配置空間の全体です．6 個のリンクは，anti-oriented には直角でしか閉じず，oriented には折り重なった
形でしか閉じません．`python scripts/verify_critical_circles.py` は一覧を検証し，6 ヒンジの主張を
例示する乱数探索を行います．

### 直角円とトーラス結び目

直角の臨界円は `Gamma_{N/2,j}`（`c = 0`，`kappa[n+2] = -kappa[n]`，`k = sin(2 pi j / N)`）で，
`critical_circle(6, 3, 1)` は古典的な六角形のカライドサイクルです．
`examples.torus_knot_binormals(cells, turns)` は `N = 3 * cells` 個のヒンジからなる oriented な
リングの明示解で，中心線は `(turns, cells)` トーラス結び目，自己絡み数 `cells * turns` は `N` の
2 乗のオーダーで増えます．鏡映双対 `transform.mirror`（`B[n] -> (-1)^n B[n]`）は `mu` を
`pi - mu` に，符号を `(-1)^N sign` に，`SL` を `N/2 - SL` に変え，`Gamma_{m,j}` と
`Gamma_{N-m,j}` を入れ替えます．

```python
from kaleidocycle import Kaleidocycle, critical_circle, mirror, torus_knot_binormals

k6 = critical_circle(6, 3, 1)         # 古典的な六角形のカライドサイクル
print(k6.torsion_angle)               # pi / 2
knot = Kaleidocycle(torus_knot_binormals(5, 2), 1)  # SL = 10
print(mirror(knot).self_linking)      # 15/2 - 10 = -5/2
```

`python scripts/build_featured_samples.py` は，これらの関数から注目サンプル（古典的な K6，
主族の K7 と K48，楕円関数族の鞍点とトーラス結び目，直角円のエネルギー最小解，`SL = 10` の K15）
を再生成します．書き出す前に，閉条件，定捩率，自己絡み数を検証します．

## 可積分変形

```python
import numpy as np

from kaleidocycle import Kaleidocycle

kc = Kaleidocycle.sample("generic_k8_nonoriented")
motion = kc.flow(-1, np.linspace(0.0, 1.0, 101))  # sine-Gordon 流（sign = -1 のみ）

print(motion.residuals.max())                     # 運動に沿った閉条件
print(np.ptp(motion.hamiltonians(3), axis=0))     # E1，E2，E3 は保存される
motion.aligned().plot()                           # 回転を除いた頂点の軌跡
```

フローは 0 でない整数 `j` で番号づけます．`j >= 1` は正の mKdV 階層の第 `j` 流 `X^(j)` で，
どちらの符号でも使えます．`j <= -1` は anti-oriented なリングの負の階層で，`X^(-1)` が半離散
sine–Gordon 流です．`integrate_curvature_flow` は曲率だけを積分し，
`hierarchy_field(kappa, j, sign=)` はそのベクトル場を返します．インターフェースの全体は
[可積分変形の API](api.md#integrable-deformation-api)（英語）にまとめています．

## 解析

`principal_family(9).axial_coordinates(phase=0.3)` は，終点を含む一周期の各頂点を
半径・連続に持ち上げた偏角・高さの順に返します．`torsion_angle=` を指定すると，
同じ曲率列について，高さの閉条件を課す前の螺進運動も調べられます．

### レポートと臨界点

`kc.report()` は，リングの不変量，ハミルトニアン `E1` と `E2`，ツイスト・ライズ・自己絡み数，
定常漸化式，閉条件の残差をまとめます．リングが捩率臨界であるのは `kc.stationary` が漸化式を
満たすときちょうどで，`kc.stationary.torsion_angle` がその捩率角です．`solvers.stationarity` は
目的関数の拘束付き勾配を測ります．`critical_point` は Lagrange 系に Newton 法を使って近くの
臨界点を求めるので，鞍点にも収束します．

```python
from kaleidocycle import Kaleidocycle, critical_point, search

kc = Kaleidocycle.sample("principal_k9_minimum")
print(kc.report())

# 複数の初期値から得た，捩率角の相異なる極小（よいものから順に並ぶ）．
for result in search(7, sign=-1, seeds=range(6)):
    print(result.value, result.kaleidocycle.metadata["seeds"])

saddle = critical_point(Kaleidocycle.random(9, sign=-1, seed=0).binormals, sign=-1)
```

### 可動性

`kc.mobility()` は，拘束を保つ運動の数を回転を除いて数えます．捩率が自由な正則リングでは
`N - 5` です．`kc.mobility(fixed_torsion=True)` は `N - 6` を，捩率臨界なリングでは `N - 5` を
与えます．臨界リングには自己応力が現れ，`stress_forms()` は応力で重み付けた拘束の定数ヘッセ行列を
運動の空間に制限します．これは `Hess(mu)` の正の定数倍で，`Gamma_{m,j}` 上での慣性指数は
`(N - m - 3, m - 3, 1)` です．`follow` は予測子・修正子法の数値接続で有限運動を追跡します．

```python
from kaleidocycle import Kaleidocycle, follow, quadratic_inertia

kc = Kaleidocycle.sample("principal_k9_minimum")
fixed = kc.mobility(fixed_torsion=True)
print(fixed.degrees_of_freedom, fixed.self_stresses)        # 4 1
print([quadratic_inertia(form) for form in fixed.stress_forms()])  # [(3, 0, 1)]

path = follow(kc.binormals, fixed.motions[:, 0], sign=-1,
              torsion_angle=kc.torsion_angle, steps=20)
```

[`notebooks/LocalDoF.ipynb`](notebooks/LocalDoF.ipynb) に計算例があります．

### 運動

`Motion` は各フレームの従法線（形 `(frames, N + 1, 3)`）を，時刻と，その運動を生んだフローとともに
持ちます．添字で各フレームを `Kaleidocycle` として取り出せます．`vertices`，`curvatures`，
`torsion_angles`，`residuals`，`hamiltonians(count)` は全フレームで値を求め，`aligned()` は
中心線の Kabsch 法による当てはめで回転を除きます．`plot`，`animate`，`save(path)` で描画・保存します．
`Motion.from_rings` は任意のリングの列，たとえば臨界円の位相を動かしたリングの列をまとめます．

## 3Dプリント用CADモデル

ねじれ板リンクのパラメトリック 3D CAD 出力（`.stl`，`.step`，`.3mf`）には，オプションの
`build123d` を使います．Studio の **Pins / Snap-in → Clearances & gaps (mm)** では，ナックル間の軸方向の隙間と，
ナックルと板の縁の隙間を調節できます．ピン式では保持側と回転側の穴のクリアランスを個別に設定できます．
円錐式ではソケットが組立時にたわむための隙間，一体造形のリングを有効にするとリングと板の間の隙間も調節できます．
設定した寸法はプレビューと STL・3MF 出力に反映されます．**Warn below (mm)** は **Check contacts** で
リンクどうしの接近を検出する距離のしきい値です（既定値 0.4 mm）．しきい値を下回ると，測定した隙間が最小の姿勢で停止し，
ビューポートに該当する2本のリンク番号と隙間（mm）を表示します．模型を動かした後も **Closest pose** でその姿勢に戻れます．
STEP の出力には Python パッケージを使います．
Studio での造形手順は [3D print](#3d-print) を参照してください．

```bash
python -m pip install -e ".[cad]"
```

`build123d` がすでに conda 環境に入っていれば，追加のインストールは不要です．

```python
from kaleidocycle import (
    Kaleidocycle,
    check_kaleidocycle_clearance,
    export_kaleidocycle,
    export_twisted_plate,
)

# 捩率角，帯の幅，辺の長さを指定して 1 つのリンクを出力する
export_twisted_plate(
    "unit.stl",
    torsion_angle=72.8,
    ribbon_width=43.0,
    edge_length=29.0,
    degrees=True,
    with_ring=False,  # True にすると一体造形のリングも含める
)

# カライドサイクルのリンク．.3mf では N 個のユニットを 1 枚のプレートに並べる
kc = Kaleidocycle.sample("principal_k7_minimum")
export_kaleidocycle(kc, "k7_plate.3mf", ribbon_width=43.0, edge_length=29.0, with_ring=True)
export_kaleidocycle(kc, "k7_plate_cone.3mf", hinge_type="cone")  # スナップ式のヒンジ
export_kaleidocycle(kc, "k7_assembly.step", assembly=True)

# 1 回転分の接触チェック（上のどの出力でも自動で実行される）
print(check_kaleidocycle_clearance(kc, ribbon_width=43.0, edge_length=29.0).summary())
```

`.3mf` の出力は，スライサーのプロジェクト設定を含まない素の 3MF（コア仕様）です．そのため
Bambu Studio，OrcaSlicer，PrusaSlicer はジオメトリとして開き，現在選んでいるプリンタ，
フィラメント，プロセスのプリセットをそのまま使います．各ユニットは 1 つのオブジェクトで
（`with_ring=True` のときは `plate` と `ring` のパーツを持ち），ベッドに接地した状態で
`bed_center=(128, 128)`（256 mm ベッドの中心．小さいプリンタでは別の値を指定）の周りに並びます．
Bambu Studio 02.08.02 は，Bambu のプロジェクト設定を持たない 3MF に対して
"3mf file has invalid config, load geometry data only" という通知を出します．これは 02.08.04
で修正されており，どちらのバージョンでもジオメトリは読み込まれます．

### ヒンジの種類

2 種類のヒンジ（`hinge_type`）で，NovemberKou さんによる印刷用デザインを再現しています．

- `"pin"`（既定，"Material-saving Design"）: 隣り合うリンクを八角形のヒンジピン
  （`build_hinge_pin`）でつなぎます．プリントプレートにはユニットごとに 1 本のピン
  （オブジェクト `hinge_pin`，寝かせた状態．省くには `with_pins=False`）が含まれ，
  組立体ではピンが所定の位置に表示されます．ピンは角から角までが 4 mm（`pin_diameter`）で，
  直径 1.8 mm の中空の芯と両端の 0.5 mm の面取りを持ちます．下側のナックルは 4.18 mm の穴で
  ピンを保持します（角での隙間 `pin_fit_clearance=0.09`）．FDM プリンタでは横向きの穴が少し小さめに
  仕上がるので，これでしっかり押し込む程度のはめ合いになります．隣のリンクの上側のナックルは
  4.6 mm の穴でピンの周りを回ります（`pin_clearance=0.3`）．ナックルは直径 7 mm，軸方向の隙間は
  0.4 mm（`hinge_gap`）で，相手のナックルの上をブリッジで渡る板の縁とナックルの間も 0.4 mm
  あけています（`gap`）．穴は上部が平らな涙滴形で，平らな部分を穴の円より 0.3 mm 上に置いているので，
  サポートなしで印刷でき，ブリッジが垂れても回るピンに触れません．これらの隙間は参照デザイン
  （4.0 mm と 4.4 mm の穴，0.2 mm の隙間）より広くしてあります．参照デザインの寸法では，試し印刷で
  ピンが入らず，ナックルの回転も固かったためです．それでもピンが入らなければ `pin_fit_clearance` を
  少し上げ，抜けてしまうなら下げてください（試し印刷では 0.07 mm できつすぎ，0.1 mm で緩すぎました）．ヒンジが固い場合は `pin_clearance`，
  `hinge_gap`，`gap` を上げてください．
- `"cone"`（"Twisted Plate with Ring"）: 別部品はありません．外側の 2 つの下側ナックルに
  底面の直径 4 mm，60 度の円錐（`cone_diameter`，`cone_angle`）があり，隣のリンクの上側ナックルの
  外端にあるソケットにはまります．軸方向の遊びは 0.2 mm（円錐面の法線方向に 0.17 mm）です．
  ナックルは直径 6 mm で，ソケット側のナックルは内側に 2.25 mm の隙間（`snap_gap`）を持ち，
  組み立てるときに円錐の先端（約 0.95 mm）を乗り越えてたわめるようになっています．

板の厚みは既定で 2.4 mm（`body_thickness`，0.4 mm ノズルで 6 本分）で，薄い板より印刷に失敗しにくくなっています．
既定の帯の幅は 43 mm です．上の主族の K7 で辺の長さを 29 mm にすると，
幅が 44–45 mm では 2 つ隣のリンクどうしがリングの中心付近で接触しますが，43 mm なら 1 回転を通して
少なくとも 0.66 mm 離れています．板を厚くするとこの余裕は減りますが，どの出力でも自動で検査されます．

### 接触チェック

どの出力でも，まず部品の接触を検査します（`kaleidocycle.cad_check`）．`check_hinge_fit`
はリンクをその複製とつなぎ，ナックル，ピン，円錐，ソケットが離れていることを確認します．
ピンは保持するナックルに触れてもよいですが，食い込んではいけません．カライドサイクルの場合は，`check_kaleidocycle_clearance` がさらに
第 1 mKdV フロー `X^(1)` で 1 回転を追跡し，すべてのリンクの組の距離を測ります．
ヒンジを共有しないリンクどうしは `min_clearance`（0.4 mm）以上離れている必要があり，
隣り合うリンクはヒンジ以外で接してはいけません．接触があると `ClearanceWarning`
（`check_clearance="error"` なら `ClearanceError`）を出します．`check_clearance=False`
でチェックを省略できます．一体造形のリングは印刷時の位置で検査します．

## 開発

- `pytest` でテストを実行します．build123d が必要なテストには `cad` のマーカーが付いており，
  `pytest -m "not cad"` で除外できます．
- `ruff format` と `ruff check` で，1 行 88 文字の PEP 8 に揃えます．
- `node web/test_sim.js` はスタジオの数値計算を Python パッケージと，`node web/test_print.js`
  は 3D print のリンクを build123d と照合します．ほかの `web/test_*.js` は解析ツールを検査し，
  `test_stationary.js` は閉じ角，臨界円の一覧，流の比例定数，閉じ欠損を扱います．

| スクリプト | 用途 |
| --- | --- |
| [`build_web_samples.py`](scripts/build_web_samples.py) | `data/kaleidocycles/` を変更した後に `catalog.json` と `web/sample-fallback.js` を再生成． |
| [`build_featured_samples.py`](scripts/build_featured_samples.py) | 厳密解の注目サンプルとフォールバックを再生成． |
| [`build_self_crossing.py`](scripts/build_self_crossing.py) | `data/counterexamples/` から自己交差のサンプルを再生成． |
| [`verify_critical_circles.py`](scripts/verify_critical_circles.py) | 一定の範囲の `N` について，すべての臨界円で閉条件，臨界性，ヘッセ行列の慣性指数，軸のまわりの巻き数，`<V, A> = N` を検証し，6 ヒンジの閉じたリングを乱数で探索． |
| [`vendor_manifold.py`](scripts/vendor_manifold.py) | npm パッケージ manifold-3d を，スタジオの 3D print カード用に `web/vendor/manifold-classic.js` として再パッケージ． |

## その他のドキュメント

- [リポジトリの概要](../README.ja.md): 背景，論文，特許，実物のモデル．
- [API リファレンス](api.md)（英語）: 可積分変形の API．
- [Kaleidocycle Studio](#kaleidocycle-studio) では，ブラウザ上での操作方法，解析機能，造形設定を説明しています．
- [自己交差の証明データ](data/counterexamples/README.md)（英語）: 精度保証付きの K12
  自己交差のデータ形式．

## 参考文献

- Shizuo Kaji, Kenji Kajiwara, Shota Shigetomi,
  [*An explicit construction of Kaleidocycles by elliptic theta functions*](https://doi.org/10.1111/sapm.70224),
  Studies in Applied Mathematics 156(5) (2026), e70224,
  [arXiv:2308.04977](https://arxiv.org/abs/2308.04977): `theta.py` のテータ関数による構成．
- Shizuo Kaji, Kenji Kajiwara, Hyeongki Park,
  [*Linkage Mechanisms Governed by Integrable Deformations of Discrete Space Curves*](https://arxiv.org/abs/1903.06360),
  in *Nonlinear Systems and Their Remarkable Mathematical Structures*, Vol. 2,
  CRC Press, 2019: 半離散 mKdV 方程式・sine–Gordon 方程式による運動．
- *Integrable deformations of Kaleidocycles*（原稿）: `integrable.py`，`holonomy.py`，
  `line_complex.py`，`stationary.py`，`elliptic.py`，`IntegrableTheorems.ipynb` の
  基礎となる階層，楕円関数族，定理．

論文や解説記事の一覧は [リポジトリの README](../README.ja.md#参考資料) を参照してください．
