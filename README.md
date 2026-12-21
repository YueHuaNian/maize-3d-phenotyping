# 从一株玉米的三维扫描到株型评分

[手册首页](https://yuehuanian.github.io/maize-3d-phenotyping/)　·　**[旋转查看这株玉米](https://yuehuanian.github.io/maize-3d-phenotyping/#plant)**　·　[三维重建图解](https://yuehuanian.github.io/maize-3d-phenotyping/#c3)　·　[参数速查](https://yuehuanian.github.io/maize-3d-phenotyping/#c7)

**一片叶子从茎秆旁直立伸出，末端又弯了下来。它算紧缩、舒展，还是下垂？**

这个项目把扫描得到的散点连成叶面，测出叶子在什么高度长出、向哪个方向伸展、占多大空间。程序再把各片叶放回整株，看冠层哪里宽、叶片互相遮挡多少，最后给出株型和叶形两个分数。

![同一株玉米从点云、标出一片叶到按叶姿着色的三维重建](docs/figures/overview.png)

三幅图都是植株 **1-1-2**，视角相同。中图的橙色只标出我们要追踪的 **1 号叶**。右图的颜色改为表示类别，沿着右上方的长叶看，它现在是绿色的舒展型。

<!-- plant-viewer -->

[跟着这片叶读完整个过程 →](docs/01-项目原理与技术路线.md)　·　[直接看运行方法](docs/08-运行与结果说明.md)　·　[查参数依据](docs/07-参数与依据.md)

## 一片叶能告诉我们什么

| 从哪里看 | 这次算出了什么 | 读数说明 |
|---|---|---|
| 叶基 | 茎叶角 **27.36°** | 这片叶起初比较直立 |
| 整片叶 | 相对投影面积 **0.9501** | 它从上方看相当宽大，投影量接近同株最大值 |
| 同株的 6 片叶 | 1 片紧缩、4 片舒展、1 片下垂 | 程序综合五项特征判类，叶基角度只占一项 |
| 整株 | 综合分 **73.76**，在 14 株中排第 **9** | 叶姿组成接近目标，冠层轮廓与目标相差较大 |

这里的分数表示**与指定株型的相似程度**。它不能直接预测产量，也不能单凭一次排名认定品种优劣。上层直立、中层舒展、下层较平的方向有[玉米冠层研究](https://pubmed.ncbi.nlm.nih.gov/38866052/)支持。具体参考角、目标比例和打分权重由本项目设定。

## 从哪个问题开始读

| 想了解 | 图解手册 |
|---|---|
| 扫描仪提供了什么，哪些信息要提前标注？ | [01　从散点到排名](docs/01-项目原理与技术路线.md) |
| 去掉了哪些点，会不会误删叶尖？ | [02　点云预处理](docs/02-点云预处理.md) |
| 两个扫描点之间的叶面从哪里来？ | [03　中脉、宽度和曲面](docs/03-三维重建.md) |
| 茎叶角、叶面积、遮挡和冠层宽度怎样测？ | [04　单叶与整株表型](docs/04-表型提取.md) |
| 叶基直立，为什么还会判为舒展？ | [05　叶姿分类](docs/05-叶姿分类.md) |
| 叶形分和株型分怎样合成总分？ | [06　手算一次株型评分](docs/06-株型评价.md) |
| 15%、25°、0.5 这些数是谁定的？ | [07　参数来源、影响和计算公式](docs/07-参数与依据.md) |
| 怎样运行、打开三维模型、检查可疑叶片？ | [08　运行与结果说明](docs/08-运行与结果说明.md) |
| 哪些结论有论文支持？ | [09　参考文献和项目记录](docs/09-参考文献.md) |

## 快速开始

准备好**同名、同坐标、同行序**的 TXT 点云和 CSV 逐点标签。CSV 需事先标明茎秆和每一片叶，程序不会自动给未分割的点云编号。人工叶姿类别仅在训练监督分类器时需要。[查看输入示例](docs/01-项目原理与技术路线.md#输入文件)

在仓库根目录激活 Python 环境。首次使用先运行 `python -m pip install -r requirements.txt`。下面五条命令使用同一批多株数据，换批次时换一个新目录。

```bash
python scripts/run.py --input-root dataset --run-dir outputs/run_a
python scripts/extract_traits.py --run-dir outputs/run_a
python scripts/classify_leaf_pose.py --run-dir outputs/run_a
python scripts/compute_index.py --run-dir outputs/run_a
python scripts/visualize.py --run-dir outputs/run_a --export-viewer outputs/run_a/viewer
```

打开 `outputs/run_a/viewer/index.html` 查看整株。想先看数字，打开 `outputs/run_a/index/plant_ideotype_index.csv`。想查一片叶，按植株号和叶号在 `traits/leaf_traits.csv` 中查找。

只有一株时，先[重建并查看单株](scripts/README.md#第一次运行)。默认分类要用多株数据训练，也可[复用已有模型](scripts/README.md#用已有模型预测新植株)。

## 生成离线图解版

在仓库根目录用 PowerShell 7 运行 `./docs/build-guide.ps1`，可生成或更新 `outputs/玉米三维表型图解.html`。把这一个文件复制到其他电脑即可阅读，12 张图和可旋转的单株模型已内嵌。图解版保留参数速查表，完整数学推导见 [第 07 章](docs/07-参数与依据.md)。

手册中的模型只含 1-1-2 的六片叶面网格、叶姿类别和茎秆中心线。坐标已平移并等比缩放，茎秆线宽仅为方便观察。复现时，在手册示例批次完成分类和评分后运行 `python docs/viewer/export.py outputs/doc_example` 更新展示模型，再构建手册。测量请使用原批次的表型表。

## 阅读示例的范围

手册用本地 14 株、90 片叶的默认流程复算，示例采用五因素 K-means。原始数据和批次输出保存在本地。仓库保留图解和[制图脚本](docs/figures/render.py)。输入说明没有给出长度单位，因此示例沿用扫描坐标单位。

[命令和可选参数](scripts/README.md)　·　[回归测试入口](scripts/run_tests.py)　·　[算法源码](src/maize_leaf/)
