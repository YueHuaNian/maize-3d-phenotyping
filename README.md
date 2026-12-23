# 一株玉米的叶子是怎样展开的？

[打开图解手册](https://yuehuanian.github.io/maize-3d-phenotyping/)　·　[旋转三维玉米](https://yuehuanian.github.io/maize-3d-phenotyping/#plant)　·　[在自己的电脑上运行](#快速开始)

**看下面中图的橙色长叶。它从茎旁斜向上长，到了末端又弯下来。如果让你选一个词形容它，你会选「紧缩」「舒展」还是「下垂」？**

![同一株玉米从扫描点到叶姿分类，橙色长叶是接下来要追踪的 1 号叶](docs/figures/overview.png)

这是玉米 `1-1-2` 的 **1 号叶**。顺着中图的橙色长叶看向右图，同一片叶变成了绿色。程序把它归为**舒展**。

试着从侧面和正上方各看一次。侧面能看出它往哪儿长，俯视能看出它铺开了多大。两个方向给出了不同的线索。

<!-- plant-viewer -->

## 为什么是舒展？

**只看叶子刚长出来的一小段，很容易猜错。** 1 号叶与茎秆的夹角只有 28.65°，比 2 号叶的 37.56° 更直。可从上往下看，1 号叶各小块的投影面积加起来，约为 2 号叶的 **3.85 倍**。整片叶已经充分展开。

| 同一株上的两片叶 | 刚离开茎秆时的夹角 | 从上方看的投影量，最大的一片记作 100% | 程序分到哪一组 |
|---|---:|---:|---|
| 1 号叶 | 28.65° | 100% | 舒展 |
| 2 号叶 | 37.56° | 26% | 紧缩 |

这个项目从**已经标好每片叶编号的三维扫描点**出发，重建叶面，量出角度、面积和弯曲程度，再比较整株的样子与指定目标有多接近。示例株有 6 片叶，综合得分 **74.17**，在本批 14 株中排第 9。这个名次只说明它与这套株型目标的接近程度。判断产量还需要田间数据。

## 顺着一片叶读下去

| 你可能想问 | 在哪里看 |
|---|---|
| 扫描仪真的能认出哪几个点是一片叶吗？ | [01　先认清点和标签](docs/01-项目原理与技术路线.md) |
| 5,352 个点，为什么去掉 164 个？ | [02　找出离群的点](docs/02-点云预处理.md) |
| 点与点之间是空的，叶面怎么连出来？ | [03　从 5,188 个点算出叶宽](docs/03-三维重建.md) |
| 同一片叶为什么会有三种面积？ | [04　量角度，看影子](docs/04-表型提取.md) |
| 一片叶往上长，另一片更小，怎么分组？ | [05　比较同株的两片叶](docs/05-叶姿分类.md) |
| 74.17 分是怎么算的？ | [06　亲手算一次总分](docs/06-株型评价.md) |
| 哪些数字有数学依据，哪些由人设定？ | [07　参数和推导](docs/07-参数与依据.md) |
| 模型看着很完整，怎么发现可疑的地方？ | [08　运行和检查结果](docs/08-运行与结果说明.md) |
| 想核对论文和过去的实验记录？ | [09　按问题查来源](docs/09-参考文献.md) |

## 快速开始

只想看示例，打开[在线手册](https://yuehuanian.github.io/maize-3d-phenotyping/)即可。要分析自己的玉米，先准备两份同名文件。一份 TXT 记录点的位置，另一份 CSV 按同一顺序记录它属于茎还是哪片叶。程序依赖这些编号。默认流程不要求你预先判断叶姿。[输入示例](docs/01-项目原理与技术路线.md#输入文件)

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

在仓库根目录用 PowerShell 7 运行 `./docs/build-guide.ps1`，可生成或更新 `outputs/玉米三维表型图解.html`。把这一个文件复制到其他电脑即可阅读，14 张图和可旋转的单株模型已内嵌。图解版保留参数速查表，完整数学推导见 [第 07 章](docs/07-参数与依据.md)。

手册中的模型只含 1-1-2 的六片叶面网格、叶姿类别和茎秆中心线。坐标已平移并等比缩放，茎秆线宽仅为方便观察。复现时，在包含示例株的批次完成分类和评分后运行 `python docs/viewer/export.py outputs/run_a` 更新展示模型，再构建手册。测量请使用原批次的表型表。

## 阅读示例的范围

本版插图、三维模型和读数来自同一批 14 株、90 片叶的重建结果，示例采用五因素 K-means。原始数据和批次输出保存在本地。仓库保留图解和[制图脚本](docs/figures/render.py)。输入说明没有给出长度单位，因此示例沿用扫描坐标单位。

[命令和可选参数](scripts/README.md)　·　[回归测试入口](scripts/run_tests.py)　·　[算法源码](src/maize_leaf/)
