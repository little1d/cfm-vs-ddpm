# 小数据二维 Toy 实验：DDPM vs OT-CFM

这个项目用于辅助回答一个知乎问题：

> 在训练数据较少，例如 `n <= 1000` 的情况下，Conditional Flow Matching（CFM）相比 DDPM 是否更有优势？

实验目的不是严格证明 CFM 一定优于 DDPM，而是用简单二维分布展示一个直观现象：在小数据设置下，使用 straight / OT path 的 CFM 是否比标准 DDPM 更容易学到整体数据分布，尤其是 mode coverage 和分布形状。

正式实验结果见 [ANALYSIS.md](ANALYSIS.md)。

## 两个方法分别在学什么

DDPM 使用标准 epsilon prediction objective。给定干净样本 `x_0`，forward process 为：

```text
q(x_t | x_0) = N(sqrt(alpha_bar_t) x_0, (1 - alpha_bar_t) I)
```

网络输入 `(x_t, t)`，预测加入的噪声 `epsilon`。采样时从高斯噪声出发，用标准 DDPM reverse process 逐步反推回数据分布。默认扩散步数 `T = 100`，保证 toy experiment 运行较快。

OT-CFM 使用从数据到噪声的 straight interpolation path：

```text
x_t = (1 - t) x_0 + t x_1,  x_1 ~ N(0, I)
```

网络输入 `(x_t, t)`，预测速度场：

```text
v_t = x_1 - x_0
```

如果安装了 SciPy，mini-batch 内会用 optimal transport pairing 匹配数据点和噪声点；如果 SciPy 不可用，代码会退化为 random pairing CFM，并打印 warning。

为了公平比较，DDPM 和 OT-CFM 使用同一个 `TimeConditionedMLP`：二维点输入、sinusoidal time embedding、3 层 MLP、hidden size 128、SiLU activation。

## 为什么选择 two moons 和 eight Gaussians

`two_moons` 用来观察模型是否能学到弯曲、非高斯的二维支撑形状。

`eight_gaussians` 用来观察模型是否能覆盖多个分离 mode，而不是只生成其中一部分。

这两个分布足够简单，方便快速训练、可视化和解释；同时它们能暴露小数据生成模型里常见的 shape distortion、mode coverage 和 density mismatch 问题。

## 评价指标

`MMD` 使用 multi-scale RBF kernel，bandwidth 为：

```text
[0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
```

MMD 越低，表示生成分布越接近测试分布。

`Coverage` 对每个 test sample，检查是否存在一个足够近的 generated sample。半径根据 test set 自适应确定：每个 test sample 到第 5 近邻距离的中位数，再乘以 2。Coverage 越高，说明生成样本对真实分布的覆盖越充分。

对 `eight_gaussians`，额外统计 `mode_coverage`：8 个 Gaussian mode 中有多少个被生成样本覆盖。

## 如何运行

安装依赖：

```bash
pip install torch numpy scipy scikit-learn pandas matplotlib tqdm
```

运行单个设置：

```bash
python run.py --dataset two_moons --n_train 256 --seed 0
python run.py --dataset eight_gaussians --n_train 128 --seed 0
```

运行全部默认设置：

```bash
python run.py --all
```

快速模式，即 `training_steps = 1000`：

```bash
python run.py --all --quick
python run.py --all --quick --out_dir outputs_steps1000
```

默认设置：

- `n_train in [128, 256, 512, 1024]`
- `seeds = [0, 1, 2]`
- `n_test = 10000`
- `batch_size = 256`
- `training_steps = 5000`
- `--quick` 时 `training_steps = 1000`
- DDPM steps: `T = 100`
- OT-CFM Euler ODE steps: `100`

## 输出文件

默认输出到 `outputs/`：

- `results.csv`：每个 dataset、训练集大小、seed、method 一行。
- `summary.csv`：按 `dataset, n_train, method` 汇总 mean/std。
- `figures/*.png`：每张图包含 training samples、test samples、DDPM generated samples、OT-CFM generated samples。

## 如何解释结果

建议先看图，再看指标。小数据设置里，最直观的问题是：生成样本是否覆盖了整个真实支撑，以及是否保留了分布的整体形状。

指标上可以关注：

- 更低的 `mmd`
- 更高的 `coverage`
- `mode_coverage` 只作为 sanity check；本实验里 eight Gaussians 基本都是 8/8，不适合作为主要对比指标。

如果 OT-CFM 在这些 toy setup 中得到更高 coverage 或更清晰的整体形状，可以作为一种直观证据：straight / OT path 在这类二维小数据任务上可能比多步 denoising objective 更容易学。

但这个实验不能证明 CFM 在所有小数据任务上都优于 DDPM。特别是当训练步数从 `5000` 降到 `1000` 后，结果会更依赖数据集和指标：有些设置里 OT-CFM 的 MMD 更低，有些设置里 DDPM 的 Coverage 更高。更合理的理解是：这个 toy experiment 提供了一种观察 straight / OT path CFM 与 DDPM 差异的轻量工具，而不是一个普适优劣结论。
