# ReSwinLSTM：基于强化学习的动态窗口与邻居选择

预测 Moving MNIST 视频的后 10 帧。模型沿用 [SwinLSTM-D](https://github.com/SongTang-x/SwinLSTM/tree/4425bcfefbebfac85c9fc6c6659361b8154d5ca3) 的主干与数据加载器。在解码器的目标块，每步根据可见图像从 16 个窗口选出 12 个，保留窗内自注意力。更新后，每个活跃位置从合法八邻域中选取 3 个不同来源，融合门控消息。每帧有 192 个查询、576 条消息。窗口数和邻居数固定，具体索引随输入变化。

## 复核已记录的结果

复核需要 `records.npz` 与 `verify.py` 位于同一目录。若目录中缺少指标文件，请从随论文提交的 `V7A-code.zip` 中解压该文件，再在该目录运行以下命令。只需 NumPy，无需 GPU、数据集或权重。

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
outputs/results/ablation_v6/two_blocks_50000.pt
outputs/results/serial_grid/joint_50000.pt
```

备齐前三项后可依次运行以下命令，最后一项权重由联合训练生成。请在新的实验目录操作，验证会复用已有缓存，评估会覆盖同名结果。

```bash
python outputs/src/serial_v7a.py
python outputs/src/grid_v7a.py
python outputs/src/joint_grid.py
python outputs/src/paper_grid.py joint
python demo.py
```

1. `serial_v7a.py` 实现无放回采样、越界掩码、邻居消息聚合和 PPO 更新，并生成 8 窗 3 邻居的预训练策略。
2. `grid_v7a.py` 搜索窗口数与邻居数，在至少跳过一个窗口的配置中按验证误差选取预算。
3. `joint_grid.py` 使用两条配对轨迹更新两项策略和相邻的两个解码块，支持 --resume 续训。
4. `paper_grid.py joint` 评估完整测试集，生成 demo.py 所需的 joint_10000.npy。示例选取按误差排序接近中位数的序列，检查预测误差并生成图像。

