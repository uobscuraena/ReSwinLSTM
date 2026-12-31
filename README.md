# ReSwinLSTM：基于强化学习的动态窗口与邻居选择

ReSwinLSTM 根据 Moving MNIST 的前 10 帧预测后 10 帧。模型以 SwinLSTM-D 为主干，在解码器中依次选择执行注意力计算的窗口和参与特征融合的邻居。每步从 16 个窗口中选择 12 个，保留窗内自注意力，再为 192 个活跃位置各选 3 个合法邻居。每帧共传递 576 条邻域消息。

## 论文与源码对照

[浏览全部模型源码](src/) · [SwinLSTM 参考实现](https://github.com/SongTang-x/SwinLSTM/tree/4425bcfefbebfac85c9fc6c6659361b8154d5ca3)

|论文内容|源码入口|实现内容|
|---|---|---|
|3.1 动态窗口选择|[routing.py](src/routing.py) · [hierarchy_windows.py](src/hierarchy_windows.py)|窗口评分、无放回选择、指定窗口的注意力计算与写回|
|3.2 动态邻居选择|[routing.py](src/routing.py)|屏蔽越界方向、选择邻居、聚合门控消息|
|附录 A.1 联合训练|[train_joint.py](src/train_joint.py) · [budget_search.py](src/budget_search.py)|配对轨迹、策略更新及解码器微调|
|表 1 预算选择|[budget_search.py](src/budget_search.py)|比较 12 种窗口和邻居数量组合|
|表 2 并联与串联对比|[evaluate_model.py](src/evaluate_model.py) · [parallel_grid.py](src/parallel_grid.py)|评估本文模型和并联对照|
|表 3 推理消融|[ablation.py](src/ablation.py)|在同一模型上分别切换窗口和邻居策略|

根目录的 [demo.py](demo.py) 生成单条视频的预测示例，[verify.py](verify.py) 复核已有指标。训练和推理代码均在 [src/](src/) 下。

## 实验设置与复核条件

公开仓库提供训练、评估和统计脚本。数据集、模型权重和逐视频指标文件 `records.npz` 未随仓库发布。以下命令均在项目根目录执行。

|论文结果|实验设置|运行命令|
|---|---|---|
|表 1 · 不同预算下的验证集 MSE|在 512 条验证序列上比较 4 种窗口数和 3 种邻居数|完成策略预热后运行 `python src/budget_search.py`|
|表 2 · 串联方案（本文）|在 10 000 条测试序列上评估串联模型|加载串联权重，运行 `python src/evaluate_model.py joint`|
|表 2 · 并联方案（对照）|在相同的 10 000 条测试序列上评估并联模型|加载并联权重，运行 `python src/parallel_grid.py --eval`|
|表 3 · 固定预算下的推理消融|冻结串联模型的权重，在测试集子集上切换四种策略组合|运行 `python src/ablation.py`|

如果已有逐视频指标，可将 `records.npz` 放在 [verify.py](verify.py) 同级目录，安装 NumPy 后运行 `python verify.py`。该脚本复核表 1 的验证误差、表 2 的 MSE 和 SSIM，以及两种方案的配对 MSE 差和 95% 置信区间。表 3 需要运行模型推理。

## 表 2 · 并联与串联方案的预测精度和消息数

两组均从 16 个窗口中选择 12 个执行更新，每个查询读取 3 个邻居。读取时点以目标块的窗口更新为界。

|方案|查询位置数|邻居特征读取时点|MSE ↓|SSIM ↑|消息数/帧|
|---|---:|---|---:|---:|---:|
|并联（对照）|256|更新前|16.37904|0.958208|768|
|串联（本文）|192|更新后|16.37732|0.958213|576|

MSE 按每帧 4 096 个像素的平方误差之和计算，再对预测帧和视频取平均。并联减串联的平均 MSE 差为 0.00172，配对 95% 置信区间为 [0.00010, 0.00334]。

串联方案只在入选窗口内发起查询，目标块每帧少传递 192 条消息，降幅为 25%。两组同时改变了查询范围与读取时点，无法单独估计执行顺序的影响。消息数降幅也不能直接换算为整网加速比。

## 表 3 · 固定预算下的推理消融

准备好下文所列权重和数据后，运行 `python src/ablation.py`。使用同一份联合训练权重，对测试集索引 5000 至 5511（含两端）的 512 条序列逐一切换策略。每步执行 12 个窗口，每个活跃位置读取 3 个合法邻居。固定窗口按预设顺序取前 12 个，固定邻居按方向优先级筛选。四组均保留窗口内的注意力与邻居消息融合。

|窗口选择|邻居选择|MSE ↓|SSIM ↑|
|---|---|---:|---:|
|固定|固定|18.62170|0.952540|
|固定|动态|18.61581|0.952557|
|动态|固定|15.62026|0.959853|
|动态|动态|15.62067|0.959862|

在动态邻居条件下，固定窗口使 MSE 增加 2.99514。动态窗口条件下，固定邻居与动态邻居的 MSE 差为 −0.00042，配对 95% 区间为 [−0.00941, 0.00858]。这组实验支持动态选窗的作用，尚不能确认动态邻居带来独立的精度增益。上述结果只反映同一模型在推理时替换策略的影响，不能与全量测试均值直接比较。

## 数据集与上游代码

- 测试集使用 [Moving MNIST 官方页面](https://www.cs.toronto.edu/~nitish/unsupervised_video/) 的 [mnist_test_seq.npy](https://www.cs.toronto.edu/~nitish/unsupervised_video/mnist_test_seq.npy)。数组形状为 (20, 10000, 64, 64)，前 10 帧为输入，后 10 帧为目标。文件放入 `work/official_SwinLSTM/data/`。
- 训练和验证使用 [MNIST 训练图像压缩包](https://github.com/SongTang-x/SwinLSTM/blob/4425bcfefbebfac85c9fc6c6659361b8154d5ca3/data/train-images-idx3-ubyte.gz)，保留 gzip 格式放入同一 data 目录。加载器分别从索引区间 [0,10000) 和 [10000,13000) 生成双数字视频。验证集使用 512 条序列。
- 测试文件 SHA-256 为 `c2a3e8d3939c001ab77bf543f130157424efa486bb4d0974d2cebb773b13f8b3`。
- 主干参考 Tang 等的 [SwinLSTM 原论文](https://openaccess.thecvf.com/content/ICCV2023/html/Tang_SwinLSTM_Improving_Spatiotemporal_Prediction_Accuracy_using_Swin_Transformer_and_LSTM_ICCV_2023_paper.html)。上游源码、数据集和权重需另行准备。

```bash
git clone https://github.com/SongTang-x/SwinLSTM.git work/official_SwinLSTM
git -C work/official_SwinLSTM checkout 4425bcfefbebfac85c9fc6c6659361b8154d5ca3
curl -fL https://www.cs.toronto.edu/~nitish/unsupervised_video/mnist_test_seq.npy -o work/official_SwinLSTM/data/mnist_test_seq.npy
```

## 训练与推理

模型依赖 CUDA 版 PyTorch、NumPy、timm 0.4.12、einops、scikit-image 和 Pillow。串联模型推理和表 3 消融需要以下四个文件。后三项是本项目的实验检查点，未随源码发布，单独下载本仓库无法直接重现训练好的模型。

```text
work/official_SwinLSTM/Pretrained/trained_model_state_dict
outputs/checkpoints/official_multilayer5_long_ppo.pt
outputs/results/decoder_baselines/two_blocks_50000.pt
outputs/results/serial_grid/joint_50000.pt
```

评估表 2 的并联对照时，保留前三个文件，将第四项换为并联权重 `outputs/results/parallel_grid/joint_50000.pt`。并联权重也未公开。

若已有串联模型的全部四个权重文件、上游依赖和测试集，在项目根目录执行以下命令。完整评估会写入 `outputs/results/serial_grid/joint_10000.npy`，消融脚本会输出各组的 MSE、SSIM 及配对差区间。

```bash
python src/evaluate_model.py joint
python src/ablation.py
python demo.py
```

### 重新训练

策略预热脚本会在训练后调用 `src/evaluate_serial.py` 进行对照评估，该步骤还依赖 `outputs/results/decoder_baselines/eval_50000_10000.npy`。备齐该记录和前三项权重后可依次运行以下命令，最后一项权重由联合训练生成。请在新的实验目录操作，验证会复用已有缓存，评估会覆盖同名结果。

```bash
python src/routing.py
python src/budget_search.py
python src/train_joint.py
python src/evaluate_model.py joint
python demo.py
```

1. `routing.py` 实现无放回采样、越界掩码、邻居消息聚合和 PPO 更新，并生成 8 窗 3 邻居的预训练策略。
2. `budget_search.py` 搜索窗口数与邻居数，在至少跳过一个窗口的配置中按验证误差选取预算。
3. `train_joint.py` 使用两条配对轨迹更新两项策略和相邻的两个解码块，支持 --resume 续训。
4. `evaluate_model.py joint` 评估完整测试集，生成 demo.py 所需的 joint_10000.npy。示例选取按误差排序接近中位数的序列，检查预测误差并生成图像。

