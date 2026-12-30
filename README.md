# ReSwinLSTM：基于强化学习的动态窗口与邻居选择

**[全部源码](src/) · [窗口与邻居策略](src/routing.py) · [联合训练](src/train_joint.py) · [测试](src/evaluate_model.py) · [消融实验](src/ablation.py)**

预测 Moving MNIST 视频的后 10 帧。模型沿用 [SwinLSTM-D](https://github.com/SongTang-x/SwinLSTM/tree/4425bcfefbebfac85c9fc6c6659361b8154d5ca3) 的主干与数据加载器。在解码器的目标块，每步根据可见图像从 16 个窗口选出 12 个，保留窗内自注意力。更新后，每个活跃位置从合法八邻域中选取 3 个不同来源，融合门控消息。每帧有 192 个查询、576 条消息。窗口数和邻居数固定，具体索引随输入变化。

## 复核已记录的结果

复核需要 `records.npz` 与 `verify.py` 位于同一目录。若目录中缺少指标文件，请从随论文提交的 `Serial-code.zip` 中解压该文件，再在该目录运行以下命令。只需 NumPy，无需 GPU、数据集或权重。

```bash
python -m pip install numpy
python verify.py
```

脚本读取 records.npz 中的逐视频指标，计算测试均值、配对差及其 95% 置信区间，并列出 12 组验证结果。每行对应一条序列，两列依次为 MSE 与 SSIM。MSE 先对每帧 4096 个像素的平方误差求和，再对时间和序列取平均。这里复核的是已有记录，未重新运行神经网络。

|方法|测试序列数|MSE ↓|SSIM ↑|每帧消息数|
|---|---:|---:|---:|---:|
|窗口与邻居并行选择|10000|16.37904|0.958208|768|
|先选窗口再选邻居（ReSwinLSTM）|10000|16.37732|0.958213|576|

两种方法的平均误差很接近。消息数减少 25% 仅描述邻域分支，不能直接折算成整网加速比。

## 固定预算下的推理消融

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

模型依赖 CUDA 版 PyTorch、NumPy、timm 0.4.12、einops、scikit-image 和 Pillow。推理需要以下四个文件。后三项是本项目的实验检查点，未随源码发布，单独下载本仓库无法直接重现训练好的模型。

```text
work/official_SwinLSTM/Pretrained/trained_model_state_dict
outputs/checkpoints/official_multilayer5_long_ppo.pt
outputs/results/decoder_baselines/two_blocks_50000.pt
outputs/results/serial_grid/joint_50000.pt
```

备齐前三项后可依次运行以下命令，最后一项权重由联合训练生成。请在新的实验目录操作，验证会复用已有缓存，评估会覆盖同名结果。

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

