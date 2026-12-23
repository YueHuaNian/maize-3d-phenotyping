"""从同一批真实模型生成中文手册插图。用法见第 08 章。"""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib import font_manager
import numpy as np
from scipy.spatial import ConvexHull, Delaunay, cKDTree
from maize_leaf.io import discover, load_pair, read_csv
from maize_leaf.geometry import _euclidean_clusters, clean_leaf_points, geometric_median, project_points_to_curve
from maize_leaf.morphology import extract_width_profile
from maize_leaf.surface import MaizeLeafModel, triangle_areas
from maize_leaf.batch import verify_viewer_inputs, traits_metadata
from maize_leaf.traits import load_stem_spline, stem_tangent_at_point, _basal_surface_tangent_from_grid
from maize_leaf.ideotype import ideal_envelope_radius, ideal_leaf_targets_at_height

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("run", type=Path)
parser.add_argument("--models-root", type=Path, help="复用已有重建模型时指定模型目录")
parser.add_argument("--qa", type=Path, help="审查脚本所在目录，可选")
parser.add_argument("--font", default="Microsoft YaHei")
parser.add_argument("--output", type=Path, help="将插图另存到指定目录，便于逐张核对")
args = parser.parse_args()
run = args.run.resolve()
out = args.output or Path(__file__).resolve().parent
out.mkdir(parents=True, exist_ok=True)
qa = (out if args.output else run) / "figure_checks"
qa.mkdir(exist_ok=True)
if args.qa:
    sys.path.insert(0, str(args.qa))
    from audit_panel_alignment import require_matplotlib_panel_alignment
font_manager.findfont(args.font, fallback_to_default=False)
ink, jade, gold, blue, rust, fog = "#173843", "#087962", "#CB531D", "#345DA7", "#A63F62", "#DBE8E7"
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [args.font, "Arial"], "svg.fonttype": "none", "font.size": 12, "text.color": ink,
    "axes.labelcolor": ink, "axes.titlecolor": ink, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#94A7AB",
    "axes.unicode_minus": False, "pdf.fonttype": 42, "xtick.color": ink, "ytick.color": ink})
pid = "1-1-2"
models_root = args.models_root or run/"models"
verify_viewer_inputs(models_root, run/"classes/leaf_classifications.csv", run/"index")
traits_metadata(run/"traits/leaf_traits.csv")
plant = load_pair(*next(p for p in discover(ROOT/"dataset") if p[0] == pid))
folder = models_root/f"plant_{pid}"
stem = load_stem_spline(folder/"stem_centerline.json")
classes = read_csv(run/"classes/leaf_classifications.csv")
scores = read_csv(run/"index/plant_ideotype_index.csv")
plants = [r for r in scores if r["plant_id"] == pid]
assert len(plants) == 1
ps = plants[0]
cs = {int(x["leaf_id"]):x for x in classes if x["plant_id"] == pid}
models = {k:MaizeLeafModel.load(folder/f"leaves/leaf_{k:02d}_model.npz") for k in cs}
model = models[1]
colors = dict(convergent=blue, expanded=jade, drooping=gold)
xyz = plant.xyz
raw = xyz[plant.labels == 1]
clean = clean_leaf_points(raw)[0]
cluster = _euclidean_clusters(raw)[0]
assert len(raw) == len(np.unique(raw, axis=0))
removed = raw[cKDTree(clean).query(raw)[0] > 1e-10]
side = np.array([[.63, 0], [np.sqrt(1-.63**2), 0], [0, 1]])
def page(width, height, count=1):
    fig, axes = plt.subplots(1, count, figsize=(width,height), squeeze=False)
    fig.subplots_adjust(left=.04, right=.96, top=.85, bottom=.11, wspace=.13)
    return fig, axes[0]

def save(name):
    fig.canvas.draw()
    if args.qa and len(fig.axes) > 1:
        require_matplotlib_panel_alignment(fig, json_out=qa/f"{name}.json", strict=True)
    fig.savefig(out/f"{name}.png", dpi=300)
    if args.qa:
        fig.savefig(qa/f"{name}.pdf", dpi=300)
        fig.savefig(qa/f"{name}.svg", dpi=300)
    plt.close(fig)

def frame(ax, p, title, pad=.07):
    low, high = p.min(axis=0), p.max(axis=0)
    mid = (low+high)/2
    d = (high-low)*(.5+pad)
    ratio = ax.get_window_extent().width/ax.get_window_extent().height
    d[0] = max(d[0], d[1]*ratio)
    d[1] = d[0]/ratio
    ax.set(xlim=(mid[0]-d[0],mid[0]+d[0]),ylim=(mid[1]-d[1],mid[1]+d[1]))
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()
    ax.set_title(title, fontsize=14, pad=9)

def mesh(ax, m, proj, color, grid=False):
    sv, f = m.mesh_grid(70,17)
    v = m.evaluate(sv)
    depth = v @ np.cross(proj[:,0],proj[:,1])
    faces = f[np.argsort(depth[f].mean(axis=1))]
    ax.add_collection(PolyCollection((v @ proj)[faces], facecolors=color,
        edgecolors="#BCDFD3" if grid else color, linewidths=.26, rasterized=True))

def note(label):
    fig.text(.5,.04,label,ha="center",va="center",fontsize=11)

fig, axes = page(11,4.8,3)
for i,(ax,title) in enumerate(zip(axes,["01   扫描点","02   标出 1 号叶","03   按叶姿着色"])):
    frame(ax,xyz[plant.labels>=0] @ side,title)
    if i<2:
        ax.scatter(*(xyz @ side).T,s=1.05,color=ink if i==0 else "#A1B4B8",alpha=.8,lw=0,rasterized=True)
        if i:
            ax.scatter(*(raw @ side).T,s=.8,color=gold,lw=0,rasterized=True)
    else:
        ax.plot(*(stem[3] @ side).T,color=ink,lw=3)
        for k,m in models.items():
            mesh(ax,m,side,colors[cs[k]["pose_class"]])
note(f"植株 {pid}     /     {len(xyz):,} 个扫描点     /     {len(cs)} 片叶     /     蓝色为紧缩，绿色为舒展，橙色为下垂")
save("overview")

# 选取叶片实际跨度最大的两个正交方向，三幅图共用视角。
proj = np.linalg.svd(clean-clean.mean(axis=0),full_matrices=False)[2][:2].T
center = model.evaluate(np.c_[np.linspace(0,model.length,180),np.zeros(180)])
if ((center[-1]-center[0])@proj)[0] < 0:
    proj[:,0] *= -1
if proj[2,1] < 0:
    proj[:,1] *= -1
fig,(ax,) = page(10,4.5)
frame(ax,raw@proj,"叶号 1   /   哪些点没有进入拟合？")
ax.scatter(*(clean@proj).T,s=2,color=jade,alpha=.6,lw=0,rasterized=True)
ax.scatter(*(removed@proj).T,s=16,facecolor="none",edgecolor=gold,lw=.95)
note(f"绿色保留 {len(clean):,} 点      橙圈剔除 {len(removed)} 点      其中连通筛选去除 {len(raw)-len(cluster)} 点，局部滤波去除 {len(cluster)-len(clean)} 点")
save("clean")

fig,axes=page(11,3.45,2)
for i,ax in enumerate(axes):
    frame(ax,clean@proj,["把曲面中心线叠回扫描点","把相邻的横截面连成叶面"][i])
    if not i:
        ax.scatter(*(clean@proj).T,s=1,color=jade,alpha=.6,lw=0,rasterized=True)
    else:
        mesh(ax,model,proj,jade,True)
    ax.plot(*(center@proj).T,color=gold,lw=2)
    ax.scatter(*(center[0]@proj),s=43,color=ink,zorder=5)
note("黑点为叶基，橙线为拟合叶面的中心轨迹。网格为显示而简化。")
save("surface")

# 用保存的参考中脉和局部坐标系重现分段。三幅图始终追踪同三段。
length = model.length_obs
stations = project_points_to_curve(clean, model.midrib, length)
_, transverse, normal = model.frame.evaluate(stations)
offset = clean - model.midrib(stations)
lateral = np.sum(offset * transverse, axis=1)
height = np.sum(offset * normal, axis=1)
profile = extract_width_profile(stations, lateral, length)
edges = np.linspace(0, length, 33)
assert np.allclose(profile["s"], (edges[1:] + edges[:-1]) / 2)
assert np.allclose(profile["s"], model.width_s[1:-1])
record = json.loads((folder/"leaves/leaf_01_traits.json").read_text(encoding="utf8"))
for key in ("s", "w_obs", "q_low", "q_high"):
    np.testing.assert_allclose(profile[key], record["width_profile"][key], atol=1e-7)
assert record["fitted_points"] == len(clean)
assert cs[1]["pose_class"] == "expanded"
cuts = [(2, "A", blue), (9, "B", jade), (29, "C", rust)]

def strip(i):
    mask = (stations >= edges[i]) & (stations < edges[i+1] if i+2 < len(edges) else stations <= edges[i+1])
    assert mask.sum() == profile["counts"][i]
    return mask

# 与 axis 候选使用同一主方向和三维几何中位点。仅在这里把主方向转到图的水平方向。
assert record["geometry_method"] == "axis"
view = np.linalg.svd(clean-geometric_median(clean), full_matrices=False)[2][:2].T
if (center[-1]-center[0]) @ view[:, 0] < 0:
    view[:, 0] *= -1
if view[2, 1] < 0:
    view[:, 1] *= -1
xy = clean @ view
boundary = np.linspace(xy[:, 0].min(), xy[:, 0].max(), 25)
groups = [(xy[:, 0] >= a) & (xy[:, 0] <= b) for a, b in zip(boundary, boundary[1:])]
assert min(mask.sum() for mask in groups) >= 6
nodes = np.array([geometric_median(clean[mask]) for mask in groups]) @ view
track = model.midrib(np.linspace(0, length, 240)) @ view
fig, axes = plt.subplots(2, 1, figsize=(8.6, 7.2))
fig.subplots_adjust(left=.05, right=.95, bottom=.065, top=.92, hspace=.32)
for j, ax in enumerate(axes):
    frame(ax, xy, ["①  按从左到右的位置分成 24 组", "②  根据 24 个中心点拟合一条平滑的线"][j], pad=.035)
    if not j:
        for k, mask in enumerate(groups):
            ax.scatter(*xy[mask].T, s=4, color=jade if k % 2 else "#A5B9BF", lw=0)
        ax.vlines(boundary[1:-1], *ax.get_ylim(), lw=.55, color=ink, alpha=.24)
    else:
        ax.scatter(*xy.T, s=3, color="#CEDDDD", lw=0)
        ax.plot(*track.T, color=gold, lw=2.3)
    ax.scatter(*nodes.T, color=ink, s=33, edgecolors="white", linewidths=.8, zorder=4)
note("两图是同一片叶。左端靠近茎，每个深色圆点代表一组扫描点的中心。")
save("axis")

fig, (ax,) = page(10, 4.8)
cloud = clean @ proj
rib = model.midrib(np.linspace(0, length, 240)) @ proj
frame(ax, cloud, "从叶基出发，沿橙线选出三段", pad=.13)
ax.scatter(*cloud.T, s=3, color="#95ACB1", lw=0, alpha=.68, rasterized=True)
ax.plot(*rib.T, color=gold, lw=2.2, zorder=3)
ax.scatter(*rib[0], s=54, color=ink, zorder=4)
for i, letter, color in cuts:
    points = cloud[strip(i)]
    ax.scatter(*points.T, s=7, color=color, lw=0, zorder=2)
    xy = points[np.argmax(points[:, 1])]
    label_offset = (33, 49) if letter == "C" else (0, 24)
    ax.annotate(f"{letter}   第 {i+1} 段", xy=xy, xytext=label_offset, textcoords="offset points",
                ha="center", color=color, weight="bold", arrowprops=dict(arrowstyle="-", color=color))
note("深色点为叶基。沿橙线等分成 32 段，彩色的点分别属于第 3、10、30 段。")
save("midrib")

# 横坐标和纵坐标分别为每个点在自己最近位置处的横向、法向偏移。
sel = strip(9)
left, right = np.quantile(lateral[sel], [.02, .98])
np.testing.assert_allclose([left, right], [profile["q_low"][9], profile["q_high"][9]])
fig, (ax,) = page(8.6, 3.8)
fig.subplots_adjust(left=.025, right=.975, top=.80, bottom=.13)
ax.set_title(f"B 段   /   {sel.sum()} 个点横向分布有多宽？", pad=12, fontsize=16)
ax.set(xlim=(-.117, .103), ylim=(-.043, .036))
ax.set_axis_off()
ax.axvspan(left, right, color="#ECF6F2")
ax.axvline(0, color=ink, lw=1, ls="--")
ax.scatter(lateral[sel], height[sel], s=21, lw=0, color=jade, alpha=.68)
for x, label in [(left, f"左界  {left:.5f}"), (0, "参考中脉  0"), (right, f"右界  +{right:.5f}")]:
    if x:
        ax.vlines(x, -.027, .023, color=blue, lw=1.4)
    ax.text(x, .029, label.replace("-", "−"), ha="center", va="center", fontsize=13,
            color=blue if x else ink, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
ax.annotate("", xy=(left, -.025), xytext=(right, -.025),
            arrowprops=dict(arrowstyle="<->", color=blue, lw=1.8, shrinkA=0, shrinkB=0))
ax.text((left+right)/2, -.036, f"扫描宽度  {right-left:.5f}", ha="center", va="center",
        fontsize=14, color=blue, weight="bold", backgroundcolor="white")
note("蓝线按横向位置的第 2 和第 98 百分位确定。点的上下起伏不计入这段宽度。")
save("span")

fig, axes = page(11, 3.4, 3)
fig.subplots_adjust(left=.04, right=.96, top=.83, bottom=.22, wspace=.10)
for ax, (i, letter, color) in zip(axes, cuts):
    selected = strip(i)
    x = profile["s"][i]
    _, b, n = model.frame.evaluate(np.array([x]))
    cut = model.evaluate(np.c_[np.full(101, x), np.linspace(-1, 1, 101)]) - model.midrib(x)
    ax.set(xlim=(-.10, .10), ylim=(-.06, .06))
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()
    ax.set_title(f"{letter}   第 {i+1} 段   /   {selected.sum()} 个点", color=color, fontsize=13)
    ax.scatter(lateral[selected], height[selected], s=13, color=color, alpha=.55, lw=0)
    ax.plot(cut @ b[0], cut @ n[0], color=ink, lw=1.8)
    left, right = profile["q_low"][i], profile["q_high"][i]
    ax.annotate("", xy=(left, -.025), xytext=(right, -.025),
                arrowprops=dict(arrowstyle="|-|", color=color, lw=1.6, shrinkA=0, shrinkB=0))
    ax.text((left+right)/2, -.047, f"宽 {right-left:.4f}", color=color, ha="center")
note("三图比例相同。彩点表示窄带内的扫描点，深色线表示最后拟合的截面，标尺表示按左右边界估出的宽度。")
save("sections")

fig, (ax,) = page(10, 4.7)
fig.subplots_adjust(left=.12, right=.96, top=.80, bottom=.20)
fig.text(.06, .91, "沿中脉走，叶宽怎样变化？", fontsize=16, weight="bold")
grid = np.linspace(0, model.length, 90)
ax.scatter(100*profile["s"]/length, profile["w_obs"], s=26, color=ink, label="各段扫描宽度", zorder=3)
ax.plot(100*grid/length, model.blade.width(grid), color=gold, lw=2.2, ls="--", label="平滑的叶形曲线")
ax.plot(100*grid/length, model.width(grid), color=jade, lw=2, label="最终模型")
for i, letter, color in cuts:
    x, y = 100*profile["s"][i]/length, profile["w_obs"][i]
    ax.scatter(x, y, s=70, color=color, edgecolor="white", zorder=4)
    ax.annotate(letter, (x, y), xytext={"A": (0, -20), "B": (0, 12), "C": (-12, -29)}[letter], textcoords="offset points",
                ha="center", color=color, weight="bold")
ax.set(xlim=(0, 100), ylim=(0, .18), yticks=[0, .04, .08, .12, .16],
       xlabel="从叶基到观测末端的相对位置（%）", ylabel="叶宽（扫描单位）")
ax.legend(frameon=False, ncols=3, loc="upper right", bbox_to_anchor=(1, 1.24))
save("width")

# 在两向量张成的平面内画夹角，避免屏幕投影改变读数。
ss,vv=np.linspace(0,.15*model.length_obs,16),np.linspace(-.8,.8,17)
uv=np.stack(np.meshgrid(ss,vv,indexing="ij"),axis=-1)
patch=model.evaluate(uv.reshape(-1,2)).reshape(16,17,3)
leaf_dir,_=_basal_surface_tangent_from_grid(patch,ss,vv)
up=stem_tangent_at_point(*stem[:3],center[0])[2]
angle=np.arccos(np.clip(up@leaf_dir,-1,1))
assert abs(np.degrees(angle)-float(cs[1]["stem_leaf_angle_deg"]))<1e-6
fig,axes=page(10,4.2,2)
frame(axes[0],clean@proj,"橙色区域用于测角")
mesh(axes[0],model,proj,"#AFD8CA")
axes[0].scatter(*(patch.reshape(-1,3)@proj).T,s=5,lw=0,color=gold)
ax=axes[1]
frame(ax,np.array([[-.72,-.33],[1.35,1.4]]),"把两个方向移到同一起点",.01)
for a,col in [(0,ink),(angle,gold)]:
    ax.annotate("",xy=(np.sin(a),np.cos(a)),xytext=(0,0),arrowprops=dict(arrowstyle="->",color=col,lw=3))
t=np.linspace(0,angle,50)
ax.plot(.52*np.sin(t),.52*np.cos(t),color=blue,lw=2)
ax.text(-.06,1.0,"局部茎秆方向",ha="right")
ax.text(np.sin(angle)+.04,np.cos(angle),"叶基方向",color=gold)
ax.text(.71,.44,f"{np.degrees(angle):.2f}°",color=blue,fontsize=16,ha="center")
note("沿叶片取靠茎的前 15%，横向取中间 80%。右图把两支箭头转到正面，方便读角度。")
save("angle")

def chart(title, h=4.4):
    fig, (ax,) = page(10,h)
    fig.subplots_adjust(left=.16,right=.95,top=.81,bottom=.21)
    fig.text(.06,.91,title,fontsize=16,weight="bold")
    ax.grid(color=fog,lw=.7)
    ax.set_axisbelow(True)
    return fig, ax

env=[r for r in read_csv(run/"traits/plant_envelopes.csv") if r["plant_id"]==pid]
h=np.array([float(r["h_mid"]) for r in env])
r=np.array([float(r["radius_q95"]) for r in env])
r/=np.nanmax(r)
fig,ax=chart("从下往上看，哪一层最宽？",5)
ax.plot(ideal_envelope_radius(h),h,"--",lw=2,color=gold,label="设定的参考轮廓")
ax.plot(r,h,"o-",color=jade,label=f"{pid} 的重建轮廓")
ax.set(xlim=(0,1.1),ylim=(0,1),xlabel="相对半径（最宽层 = 1）",ylabel="整株相对高度")
fig.subplots_adjust(right=.73)
ax.legend(frameon=False,loc="upper left",bbox_to_anchor=(1,1))
save("canopy")

fig,ax=chart(f"1 号叶从茎旁斜向上长，为什么分到舒展组？",5.2)
for (c,col),lab,marker in zip(colors.items(),["紧缩","舒展","下垂"],["^","o","s"]):
    rows=[x for x in classes if x["pose_class"]==c]
    ax.scatter([float(x["stem_leaf_angle_deg"]) for x in rows],
               [float(x["rel_projected_area"]) for x in rows],s=42,marker=marker,
               color=col,edgecolors="white",linewidths=.45,label=f"{lab}  {len(rows)}")
x,y=float(cs[1]["stem_leaf_angle_deg"]),float(cs[1]["rel_projected_area"])
ax.scatter([x],[y],s=165,facecolors="none",edgecolors=ink,lw=1.6)
ax.axhline(.5,color="#77868B",ls="--",lw=1)
ax.set(xlabel="茎叶角（度）",ylabel="同株相对投影面积",ylim=(-.04,1.08))
ax.legend(frameon=False,loc="upper left",bbox_to_anchor=(1,.98))
fig.subplots_adjust(right=.79)
note("黑圈标出示例叶。虚线是紧缩候选的面积上限，图中仅展示五个分类特征中的两个。")
save("pose")

fig,ax=chart(f"植株 {pid}   /   哪一项离目标最远？",4.9)
labels=["冠层轮廓","几何受光","叶姿组成","株型指数","叶形指数","综合指数"]
vals=[100*float(ps[k]) for k in ["s_envelope","s_light","s_composition"]]
vals.extend(float(ps[k]) for k in ["arch_index_ia","leaf_index_il","composite_index_i"])
y=[6,5,4,2.7,1.7,.4]
ax.barh(y,vals,color=[gold,jade,jade,blue,blue,ink],height=.58)
ax.set_yticks(y,labels)
ax.set(xlim=(0,109),xticks=range(0,101,20))
ax.grid(False)
for yy,v in zip(y,vals):
    ax.text(v+1.1,yy,f"{v:.2f}",va="center")
note("前 3 项取平均得到株型指数。株型指数和叶形指数各占综合分的 50%。")
save("score")


fig,ax=chart(f"植株 {pid}   /   哪些叶片要回到点云检查？",4.5)
leaves=read_csv(run/"traits/leaf_traits.csv")
leaves=[r for r in leaves if r["plant_id"]==pid]
for j,(k,name,col) in enumerate([("support_far_area_fraction","远离扫描点的面积占比",blue),
                                ("midrib_gap_fraction","最长中脉缺口占比",gold)]):
    ax.bar(np.arange(len(leaves))+.18*(2*j-1),[float(r[k])*100 for r in leaves],.34,label=name,color=col)
ax.axhline(5,ls="--",color=ink,lw=1.3)
ax.set_xticks(range(len(leaves)),["叶 "+r["leaf_id"] for r in leaves])
ax.set_ylabel("占比（%）")
ax.xaxis.grid(False)
ax.legend(frameon=False,ncol=2,loc="lower center",bbox_to_anchor=(.5,.97))
fig.subplots_adjust(top=.75)
note("虚线为两项各自的复核阈值（5%）。叶宽、选模和分类另有检查，见复核清单。")
save("review")

fig,ax=chart("叶片长得越靠上，项目设定的参考角越小",4.8)
ax.grid(False)
heights=np.linspace(0,1,101)
ax.plot(heights,[ideal_leaf_targets_at_height(h)["theta_target_deg"] for h in heights],
        color=gold,lw=2,ls="--",label="设定的参考角")
ax.scatter([float(x["relative_height"]) for x in cs.values()],
           [float(x["stem_leaf_angle_deg"]) for x in cs.values()],
           color=jade,s=46,label="各叶测量值")
for k,row in cs.items():
    ax.annotate(f"叶 {k}",(float(row["relative_height"]),float(row["stem_leaf_angle_deg"])),
                xytext={1:(-32,-10),3:(6,-12),5:(6,-12)}.get(k,(6,6)),textcoords="offset points",fontsize=10)
ax.set(xlim=(-.02,1.09),ylim=(0,115),xlabel="叶基在茎秆上的相对高度",ylabel="茎叶角（度）")
ax.legend(frameon=False,loc="upper right")
save("targets")

# 第 3 章。先用保留点和连续模型重算支撑区域，核对导出的逐点、逐面标签和面积。
def scan_regions(leaf):
    m = models[leaf]
    prefix = folder / f"leaves/leaf_{leaf:02d}_"
    rec = json.loads(Path(f"{prefix}traits.json").read_text(encoding="utf8"))
    points = clean_leaf_points(plant.xyz[plant.labels == leaf])[0]
    assert len(points) == rec["fitted_points"]
    s = project_points_to_curve(points, m.midrib, m.length_obs)
    _, b, n = m.frame.evaluate(s)
    delta = points - m.midrib(s)
    y = (delta * b).sum(axis=1)
    h = (delta * n).sum(axis=1)
    uv = np.column_stack([s, y])
    nu, nv = 90, 25
    sv, faces = m.mesh_grid(nu, nv)
    vertices = m.evaluate(sv)
    st, v = sv.T
    lat = m.lateral_coordinate(st, v)
    inside = Delaunay(uv).find_simplex(np.c_[st, lat], tol=1e-10) >= 0
    tree = cKDTree(points)
    d = np.median(tree.query(points, k=2)[0][:, 1])
    radius = max(2.5*d, .75*max(m.blade.length/(nu-1), m.blade.w_max/(nv-1)))
    np.testing.assert_allclose(radius, rec["support_radius"], atol=1e-9)
    dist = tree.query(vertices)[0]
    tags = np.where(inside & (st <= m.length_obs+1e-8), (dist > radius).astype(int), 2)
    regions = tags[faces].max(axis=1)
    ply = Path(f"{prefix}surface.ply").read_text(encoding="ascii").split("end_header")[1].strip().splitlines()
    np.testing.assert_array_equal(tags, [int(row.split()[6]) for row in ply[:len(vertices)]])
    np.testing.assert_array_equal(regions, [int(row.split()[-1]) for row in ply[len(vertices):]])
    areas = np.bincount(regions, weights=triangle_areas(vertices, faces), minlength=3)
    fractions = areas / areas.sum()
    names = ("observed", "interpolated", "extrapolated")
    np.testing.assert_allclose(fractions, [rec["area_fractions"][key] for key in names])
    hull = ConvexHull(uv).vertices
    return SimpleNamespace(m=m, points=points, s=s, y=y, h=h, hull=uv[np.r_[hull, hull[0]]],
                           st=st, lat=lat, tags=tags, dist=dist, radius=radius,
                           vertices=vertices, faces=faces, regions=regions, fractions=fractions)


one, four = scan_regions(1), scan_regions(4)
m4 = four.m
L = m4.length_obs
assert np.isclose(L, m4.length)
station = 100*four.s/L
outline = four.hull * [100/L, 1]
order = np.sort(station)
i_gap = np.argmax(np.diff(order))
lo, hi = order[i_gap:i_gap+2]
# 在实际 90 × 25 网格上选出正文追踪的三个位置，避免读图时混淆顶点和面片。
p, q, r = 23*25+12, 82*25, 84*25+7
np.testing.assert_array_equal(four.tags[[p, q, r]], [1, 2, 0])
assert lo < 100*four.st[p]/L < hi and four.dist[q] < four.radius
color_map = np.array(["#16876C", "#F2C14A", "#C63D52"])
ochre, red = "#875306", color_map[2]


def region_chart(title, ylabel, limits, ticks):
    fig, (ax,) = page(8.5, 4.75)
    fig.subplots_adjust(left=.15, right=.955, top=.80, bottom=.26)
    fig.text(.055, .905, title, weight="bold", fontsize=16)
    ax.set(xlim=limits, xticks=ticks, xlabel="从叶基沿参考中脉前进的位置（%）", ylabel=ylabel)
    ax.tick_params(labelsize=11)
    return fig, ax


# 先对照原始点。被剔除的点也投到同一条参考中脉，仅用于解释缺口。
raw4 = plant.xyz[plant.labels == 4]
used4 = four.points
excluded = raw4[cKDTree(used4).query(raw4)[0] > 1e-9]
assert len(excluded) + len(used4) == len(raw4)
se = project_points_to_curve(excluded, m4.midrib, L)
ye = ((excluded-m4.midrib(se))*m4.frame.evaluate(se)[1]).sum(axis=1)
fig, axes = plt.subplots(2, 1, figsize=(8.5, 7.3), sharex=True)
fig.subplots_adjust(left=.15, right=.955, top=.918, bottom=.169, hspace=.43)
for ax in axes:
    ax.set(xlim=(-1, 101), xticks=range(0, 101, 20), ylabel="横向位置")
    ax.tick_params(labelsize=11)
    ax.axhline(0, lw=.8, color="#92AAA8", ls="--")
    ax.axvspan(lo, hi, color="#FFF2CC")
    ax.scatter(station, four.y, s=6, lw=0, color=ink, alpha=.68)
axes[0].scatter(100*se/L, ye, marker="x", lw=1.1, s=23, color="#9D4773")
axes[0].set_title(f"4 号叶原有 {len(raw4):,} 个点，叉号标出被剔除的 {len(excluded)} 个点", pad=10)
ax.set_title(f"清理后保留 {len(used4):,} 个点，蓝线只包围这些点", pad=10)
ax.set(ylim=(-.063, .079), yticks=[-.05, 0, .05], xlabel="从叶基沿参考中脉前进的位置（%）")
ax.plot(*outline.T, lw=1.6, color=blue)
ax.text((lo+hi)/2, .015, "没有保留点", ha="center", color=ochre, weight="bold")
ax.text((lo+hi)/2, -.018, f"{lo:.2f}% 到 {hi:.2f}%", ha="center", color=ochre)
note("两图用相同的横轴。黄色带标出清理后沿叶长方向最大的空缺。")
save("scangap")

fig, ax = region_chart("插值    /    估计空缺中间的叶面高度", "相对中脉的起伏", (-1, 61), range(0, 61, 10))
ax.axvspan(lo, hi, color="#FFF2CC")
ax.axhline(0, lw=.8, color="#92AAA8", ls="--")
near = (np.abs(four.y) <= .01) & (station <= 60)
ax.scatter(station[near], four.h[near], s=15, lw=0, color=ink, alpha=.58)
ss = np.linspace(0, .60*L, 601)
delta = m4.evaluate(np.c_[ss, ss*0])-m4.midrib(ss)
relief = (delta*m4.frame.evaluate(ss)[2]).sum(axis=1)
ax.plot(100*ss/L, relief, color=blue, lw=2.1)
ps = four.st[p]
ph = (four.vertices[p]-m4.midrib(ps)) @ m4.frame.evaluate(np.array([ps]))[2][0]
np.testing.assert_allclose(ph, m4.tps.evaluate([[ps/L, 0]])[0], atol=1e-9)
ax.scatter(100*ps/L, ph, s=105, color=color_map[1], edgecolor=ink, zorder=4)
ax.annotate(f"P    高度约 {ph:.5f}", xy=(100*ps/L, ph), xytext=(.425, .82),
            textcoords="axes fraction", ha="center", color=ochre, weight="bold",
            arrowprops=dict(arrowstyle="-", color=ochre, shrinkB=6))
note("蓝线是模型在横向位置 0 处的起伏。深色点只显示横向距离不超过 0.01 的扫描点。")
save("interpolation")

fig, ax = region_chart("外推    /    叶缘上有些位置超出了扫描范围", "横向位置", (88, 100.4), [88, 91, 94, 97, 100])
ax.set(ylim=(-.054, .023), yticks=[-.04, -.02, 0, .02])
# 从凸包的半平面方程取放大窗口内的上下界。截窗处不画虚假的凸包边。
equations = ConvexHull(np.c_[station, four.y]).equations
xs = np.unique(np.r_[88., outline[outline[:, 0] >= 88, 0]])
def hull_y(sign):
    a, b, c = equations[sign*equations[:, 1] > 0].T
    return sign * np.min(-sign*(a[:, None]*xs + c[:, None])/b[:, None], axis=0)

lower, upper = hull_y(-1), hull_y(1)
ax.fill_between(xs, lower, np.minimum(.023, upper), color="#E8F0F9")
visible = (station >= 88) & (four.y >= -.054) & (four.y <= .023)
ax.scatter(station[visible], four.y[visible], s=10, lw=0, color=ink, alpha=.56)
ax.plot(xs, lower, lw=1.8, color=blue)
for index, label, xytext, color, marker in [
        (q, "Q   轮廓外", (89.8, -.048), red, "D"), (r, "R   轮廓内", (98.45, -.031), jade, "o")]:
    xy = 100*four.st[index]/L, four.lat[index]
    ax.scatter(*xy, s=100, color=color, marker=marker, edgecolor="white", lw=1.2, zorder=5)
    ax.annotate(label, xy=xy, xytext=xytext, ha="center", va="center", color=color, weight="bold",
                bbox=dict(fc="white", ec="none", pad=2),
                arrowprops=dict(arrowstyle="-", lw=1.5, color=color, shrinkB=6))
note("放大第一张图的右端。深色点来自扫描，菱形 Q 和圆形 R 是重建网格上的两个顶点。")
save("extrapolation")

fig, axes = plt.subplots(2, 1, figsize=(8.5, 7.6))
fig.subplots_adjust(left=.055, right=.945, top=.91, bottom=.135, hspace=.42)
for ax, leaf, data in zip(axes, (1, 4), (one, four)):
    # 每片叶单独定向以看清正面。保留深度顺序，面积始终在投影前计算。
    a = data.vertices
    view = np.linalg.svd(a-a.mean(axis=0), full_matrices=False)[2][:2].T
    if (a[-1]-a[0]) @ view[:, 0] < 0:
        view[:, 0] *= -1
    if view[2, 1] < 0:
        view[:, 1] *= -1
    xy = a @ view
    depth = a @ np.cross(*view.T)
    idx = np.argsort(depth[data.faces].mean(axis=1))
    frame(ax, xy, f"{leaf} 号叶", pad=.03)
    ax.add_collection(PolyCollection(xy[data.faces[idx]], facecolors=color_map[data.regions[idx]],
                                     linewidths=0, antialiased=False))
    for j, label in enumerate(("观测", "插值", "外推")):
        tx = .09+.32*j
        ax.scatter(tx, -.088, marker="s", s=100, color=color_map[j], transform=ax.transAxes, clip_on=False)
        ax.text(tx+.031, -.088, f"{label}  {data.fractions[j]:.2%}", transform=ax.transAxes, va="center",
                weight="bold", fontsize=12)
note("每片叶的左端靠近茎。比例按三维三角形的实际面积计算，图中两片叶分别缩放。")
save("regions")

# 输出第 3、7 章用到的量，供更新手册时逐项核对。
affine = m4.tps.a @ [1, ps/L, 0]
print("4 号叶缺口内剔除点数", np.count_nonzero((100*se/L > lo) & (100*se/L < hi)))
print("P、Q、R 到最近点距离", four.dist[[p, q, r]], "支撑半径", four.radius)
print("P 的平面项、弯曲项、起伏", affine, ph-affine, ph)
print("4 号叶三类三角形数", np.bincount(four.regions))
print("4 号叶三类面积", np.bincount(four.regions, weights=triangle_areas(four.vertices, four.faces)))
