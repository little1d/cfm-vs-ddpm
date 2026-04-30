# Step 对比实验结果分析

本轮实验比较了两种训练预算：

- 数据集：`two_moons`、`eight_gaussians`
- 训练集大小：`n_train = 128, 256, 512, 1024`
- 随机种子：`0, 1, 2`
- 方法：`ddpm`、`ot_cfm`
- 训练步数：`1000` 和 `5000`
- 测试集大小：`10000`

结果目录：

- [outputs_steps1000/results.csv](outputs_steps1000/results.csv)
- [outputs_steps1000/summary.csv](outputs_steps1000/summary.csv)
- [outputs_steps5000/results.csv](outputs_steps5000/results.csv)
- [outputs_steps5000/summary.csv](outputs_steps5000/summary.csv)

## 总览图

### MMD

![step comparison mmd](step_comparison_mmd.png)

MMD 越低越好。这张图只画 MMD 的 mean/std，不画 mode coverage。行对应数据集，列对应训练步数；每个子图中，横轴是 `n_train`，两条曲线分别是 DDPM 和 OT-CFM。

### Coverage

![step comparison coverage](step_comparison_coverage.png)

Coverage 越高越好。这张图同样只比较 DDPM 和 OT-CFM，不画 mode coverage。`eight_gaussians` 的 mode coverage 在这些实验里基本都是 8/8，区分度很低，所以更适合作为 sanity check，而不是主要分析指标。

## 1000-Step 汇总

### Two Moons

| n_train | method | MMD mean | MMD std | Coverage mean | Coverage std |
|---:|---|---:|---:|---:|---:|
| 128 | DDPM | 0.00633 | 0.00052 | 0.9906 | 0.0011 |
| 128 | OT-CFM | 0.00607 | 0.00019 | 0.9870 | 0.0054 |
| 256 | DDPM | 0.00756 | 0.00035 | 0.9867 | 0.0071 |
| 256 | OT-CFM | 0.00622 | 0.00011 | 0.9876 | 0.0055 |
| 512 | DDPM | 0.00702 | 0.00044 | 0.9896 | 0.0025 |
| 512 | OT-CFM | 0.00609 | 0.00017 | 0.9865 | 0.0044 |
| 1024 | DDPM | 0.00711 | 0.00070 | 0.9913 | 0.0024 |
| 1024 | OT-CFM | 0.00610 | 0.00020 | 0.9871 | 0.0034 |

在 `two_moons` 上，1000 steps 时 OT-CFM 的 MMD 在所有 `n_train` 下都更低，但 Coverage 并不总是更高。这说明短训练预算下，OT-CFM 对整体分布距离有优势，但局部覆盖指标未必同步占优。

### Eight Gaussians

| n_train | method | MMD mean | MMD std | Coverage mean | Coverage std |
|---:|---|---:|---:|---:|---:|
| 128 | DDPM | 0.01827 | 0.00315 | 0.9278 | 0.0348 |
| 128 | OT-CFM | 0.01777 | 0.00302 | 0.9282 | 0.0237 |
| 256 | DDPM | 0.01622 | 0.00327 | 0.9368 | 0.0318 |
| 256 | OT-CFM | 0.01809 | 0.00052 | 0.9187 | 0.0096 |
| 512 | DDPM | 0.01504 | 0.00215 | 0.9432 | 0.0278 |
| 512 | OT-CFM | 0.01680 | 0.00211 | 0.9447 | 0.0093 |
| 1024 | DDPM | 0.01467 | 0.00104 | 0.9562 | 0.0030 |
| 1024 | OT-CFM | 0.01684 | 0.00076 | 0.9402 | 0.0030 |

在 `eight_gaussians` 上，1000 steps 时 DDPM 在 `n_train=256/512/1024` 的 MMD 更低；Coverage 则比较混合，但 `n_train=1024` 时 DDPM 明显更高。短训练预算下，OT-CFM 并没有在这个多模态分布上稳定占优。

## 5000-Step 汇总

### Two Moons

| n_train | method | MMD mean | MMD std | Coverage mean | Coverage std |
|---:|---|---:|---:|---:|---:|
| 128 | DDPM | 0.00231 | 0.00020 | 0.9657 | 0.0118 |
| 128 | OT-CFM | 0.00208 | 0.00065 | 0.9697 | 0.0245 |
| 256 | DDPM | 0.00168 | 0.00033 | 0.9804 | 0.0107 |
| 256 | OT-CFM | 0.00214 | 0.00095 | 0.9844 | 0.0009 |
| 512 | DDPM | 0.00239 | 0.00075 | 0.9822 | 0.0035 |
| 512 | OT-CFM | 0.00153 | 0.00054 | 0.9879 | 0.0050 |
| 1024 | DDPM | 0.00175 | 0.00054 | 0.9868 | 0.0028 |
| 1024 | OT-CFM | 0.00159 | 0.00081 | 0.9877 | 0.0028 |

5000 steps 时，`two_moons` 上 OT-CFM 的 Coverage 基本都更高；MMD 除 `n_train=256` 外也更低。这个结果比 1000-step 更支持“OT path 对弯曲二维分布更容易学到整体形状”的直观说法。

### Eight Gaussians

| n_train | method | MMD mean | MMD std | Coverage mean | Coverage std |
|---:|---|---:|---:|---:|---:|
| 128 | DDPM | 0.00807 | 0.00191 | 0.9424 | 0.0186 |
| 128 | OT-CFM | 0.00685 | 0.00128 | 0.9490 | 0.0117 |
| 256 | DDPM | 0.00615 | 0.00047 | 0.9444 | 0.0094 |
| 256 | OT-CFM | 0.00481 | 0.00100 | 0.9554 | 0.0039 |
| 512 | DDPM | 0.00329 | 0.00058 | 0.9543 | 0.0066 |
| 512 | OT-CFM | 0.00359 | 0.00160 | 0.9614 | 0.0072 |
| 1024 | DDPM | 0.00322 | 0.00035 | 0.9533 | 0.0097 |
| 1024 | OT-CFM | 0.00239 | 0.00099 | 0.9712 | 0.0018 |

5000 steps 时，`eight_gaussians` 上 OT-CFM 的 Coverage 在所有 `n_train` 下都更高；MMD 在 `128/256/1024` 更低，在 `512` 略高于 DDPM。相比 1000 steps，OT-CFM 在多模态分布上的表现明显改善。

## 结论

这组图比单独看表格更清楚：

- 训练预算很重要。1000 steps 下，OT-CFM 不一定优于 DDPM，尤其在 `eight_gaussians` 上。
- 5000 steps 下，OT-CFM 的 Coverage 更稳定，尤其 `eight_gaussians` 和 `two_moons` 都能看到更好的覆盖趋势。
- MMD 和 Coverage 会给出不同角度：MMD 更关注整体分布距离，Coverage 更关注 test distribution 是否被生成样本覆盖。
- mode coverage 在本实验里区分度很低，因为 eight Gaussians 基本都是 8/8，因此不作为主要图表展示。

更谨慎的知乎表述可以是：

> 在这些二维 toy 分布上，OT-CFM 并不是在所有训练预算下都稳定优于 DDPM。训练 1000 steps 时，尤其在 eight Gaussians 上 DDPM 反而更强；但训练到 5000 steps 后，OT-CFM 的 Coverage 更稳定地占优，说明 straight / OT path 可能更容易学到整体分布覆盖。这个实验只能作为直观展示，不能证明 CFM 在所有小数据任务上都优于 DDPM。
