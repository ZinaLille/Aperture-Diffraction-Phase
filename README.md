# Aperture-Diffraction-DoublePhase

把**体积散射（雾、厚介质）**建模成沿光路分布的多块薄相位屏，并比较「1 块屏」和「2 块屏」
谁更能代表真实的雾。核心是一个**固定采样、精确可微**的菲涅耳传播器（Bluestein chirp-z），
所以一块 10 µm 的屏可以放在光路的任意位置（0、z/2、…），不存在采样错位。

## 0. 状态

- **原始几何（z=2.71 m）**：体积网格 2.56 mm 装不下设计掩模在中面处的场（偏折 11.2 mm），
  导致任何掩模的 ROI 占比都被钉在 0.2%，反设计不可用。第 4 节的数据**只能当方法演示**。
- **修正几何 A（`--support-mm 0.30`，z=0.169 m）**：窗口问题消失（ROI 占比 4.4~4.8%）。
  重训后结论见第 5 节：**2 屏拟合最好（corr 0.83），但设计仍不能迁移到真实雾**，
  因为模型残差（17%）被设计优化吃掉了。瓶颈从"窗口"变成"多层拟合精度"。

## 1. 雾的物理模型（BPM）

```
E_0     = A                                   光阑
E_{k+1} = P_{Δt}[ E_k · e^{i φ_k} ]           k = 0 … N-2      沿光路逐层
I       = | P_{z - ΣΔt}[ E_{N-1} · e^{i φ_{N-1}} ] |²
```

每层的相位屏是**各向同性高斯随机场**：

```
φ_k(x) ~ GRF( ℓ , σ_layer )        ⟨φ⟩ = 0，⟨φ²⟩ = σ_layer²
ℓ                                  横向相关长度（雾滴尺寸/粒径）
σ_layer = k·δn·Δz                  k = 2π/λ，δn 折射率起伏，Δz 层厚
```

由此得到的三个可解释量：

```
总相位起伏      σ_total = √N · σ_layer
单层散射角      θ_s ≈ λ/(πℓ)
多次散射后光晕  R_halo ≈ z · θ_s · √N   （N 层累计）
```

数据里雾占据光路 **[0, z/2]**，层间距 Δt = (z/2)/(N−1)，所有样本共用同一套相位屏
（固定的介质）。

## 2. 传播器

`physics.fresnel(field, z, wavelength, dx_in, dx_out=None, out=None)`

- 二维可分离的精确 Fresnel 积分（Bluestein chirp-z），任意输入/输出采样；
- 已验证：1D/2D 对暴力矩阵相对误差 **1e-7**，同网格传播能量守恒；
- **为什么不用普通角谱**：其传递函数的二次相位在频率域变化太快，
  `λ·z·f_max·Δf > 1/2` 时相邻频率相位步进超过 π，离散逆变换就混叠了。
  本工程要把 10 µm 的屏放在 z/2，正好落在这个失效区。

## 3. 文件

```
physics.py          传播器、相位屏、压缩、指标
generate.py         生成体积雾数据（N 层）
train.py            拟合 1 / 2 块屏（固定平面 0 与 z/2）
design.py           用拟合好的屏做反设计
validate_physics.py 传播器的数值验收
```

```bash
python validate_physics.py                # ①1D ②2D ③能量

python generate.py --samples 400 --layers 5 --rms 0.6 --correlation-um 120 --out data/fog5

python train.py --data data/fog5 --planes 1 --epochs 60 --out runs/fog5_p1
python train.py --data data/fog5 --planes 2 --epochs 60 --out runs/fog5_p2

python design.py --run runs/fog5_p2 --char Z --modulation gray --out design_runs/Z_p2
```

参数：`--support-mm 1.2`（光阑支撑，决定 z）、`--nf 1`、`--grid 256`、`--pitch-um 10`。

## 4. 实测（400 样本，5 层雾，每层 rms 0.6 rad，ℓ=120 µm，z=2.71 m）

| 模型 | test MAE | test corr | 拟合出的屏 rms |
|---|---:|---:|---|
| 1 块屏（0） | 6.76e-3 | 0.525 | [0.20] |
| **2 块屏（0, z/2）** | **1.52e-3** | **0.960** | [0.55, 0.67] |

**2 块屏比 1 块屏好 4.4 倍**，和 1D 精确实验的结论一致：雾是沿光路分布的，
用一块物面屏去代表它，损失的是"光在到达屏之前已经被衍射铺开"这一部分，
物面屏无论如何补不回来。

## 5. 反设计的现状（重要）

修正几何（`--support-mm 1.2 --nf 9` → z=0.301 m，中面偏移 1.5 mm 落在 2.56 mm 窗口内）
之后重跑。**关键：屏幕必须铺在雾所在的 [0, z/2] 区间**（旧版把 K 块屏铺到 ~z，位置对不上，
层数越多越差——这解释了 3/4 屏的异常）。

400 样本、5 层雾（每层 0.6 rad、ℓ=120 µm）：

| 模型 | 拟合 corr | 设计自评 | **真实 5 层雾** |
|---|---:|---:|---:|
| 1 屏（物面） | 0.601 | 0.934 | 0.059 |
| 2 屏（0, z/2） | 0.672 | 0.953 | −0.016 |
| **5 屏（铺满 [0,z/2]）** | **0.984** | 0.995 | **0.894** |
| **5 屏 · 纯相位** | **0.984** | 1.000 | **0.881** |

结论：

1. **2 块屏不够**——雾有 5 层，2 块屏拟合只有 0.67，设计把这 33% 残差全吃掉，真实 −0.02。
2. **5 块屏（位置对齐）可以**——拟合 0.984，设计真实 **0.89**（相位掩模 0.88）。
3. **迁移条件**：拟合 corr ≳0.99。对照 Phase 工程单屏 0.9998 → 设计 0.98；
   这里 0.984 → 0.89，剩下的 1.6% 残差正好对应 0.10 的设计损失。

## 6. 产物

```
data/fog5/     apertures.npy  patterns.npy  splits.npz  fog_layers.npy  manifest.json
runs/fog5_p2/  screens.npy  history.csv  selection.json
design_runs/   aperture.npy  pattern.npy  target.npy  comparison.png  result.json
```

`screens.npy` 形状 (planes, grid, grid)，就是拟合出来的相位屏（弧度）。
