# E2B 深解码与进程退出复测

服务器为单张 MetaX C550，MACA 3.10.2.6，模型为 google/gemma-4-E2B-it BF16，HF eager 参考版本为 5.24.1。沿用相同 chat template 和 greedy 策略，将生成上限设为 128，允许提前 EOS。增加一条 8 秒、16 kHz、440 Hz 的合成音频。原始数据在服务器 /data/gemma4-c550/logs/deep-validation。

## 逐 token 和数值结果

25 条输入 ID 全部相同。修正后 16/20 文本、2/2 图像和 3/3 音频的完整输出 ID 相同。测试以首个生成 token 为第 1 步。

|样本|HF 生成长度|最终结果|
|---|---:|---|
|Translate hello into French.|47|第 39 步分叉|
|Finish this sentence: The sun rises in the|128|第 17 步分叉|
|What do bees make?|128|第 82 步分叉|
|What is water made of?|128|第 121 步分叉|
|0.5 秒、1.5 秒、8 秒音频|14、12、65|均逐 token 匹配，包括 EOS|

|音频长度|修正前 merged 最大绝对误差 / cosine|修正后|
|---|---:|---:|
|0.5 秒|0.4375 / 0.9998534|0.34375 / 0.9999205|
|1.5 秒|4.8125 / 0.9972690|3.390625 / 0.9984243|
|8 秒|4.640625 / 0.9966819|4.859375 / 0.9951057|

C550 的 convolution 以 FP32 累加，layer_norm 在 FP32 中求均值、方差，rms_norm 实例化 float 归约。局部注意力把 Q/K/V 转至 FP32，FP32 softmax 与 AV 后才转回 BF16。Gemma4AudioRelPositionalEncoding 在实际加载的 BF16 HF 模型中持有 BF16 inv_timescales。实测它与 FP32 指数计算后转 BF16 的频率逐元素相同。旧实现的全 FP32 相位公式与 HF 位置表最大差为 0.044921875。设备内核现按 HF 对频率和乘积相位舍入，再算 sin/cos。

原实现对 8 秒音频在第 10 步分叉。固定相同的前九个 token，以 HF 原始投影运行 HF 解码器，第十步 token 607 和 4180 的分数同为 18.25。仅换入旧原生投影，同一 HF 解码器给出 18.0 和 17.875，两次均选 607。该对照说明输出对主干和舍入也敏感。修正后 8 秒合成样本的输出匹配，但其全局 embedding 误差仍应保留记录。

## 退出与部署

旧安装器的 os.cp 在已有目标上保留 inode 并改写内容。已用临时文件及硬链接直接确认。开发期曾在旧回归运行中再次安装共享库。现在安装器在同目录完成复制后用 os.mv 替换目标；硬链接实验确认旧 inode 保持原内容。worker 正常退出循环时，此处仅对 kimi_k3 显式同步设备流。在宿主析构路径，InferEngine 停止并 join worker 后再释放它们；成员销毁顺序使模型及 KV 所有者先于 Runtime 释放。Runtime 在其析构中再次同步，释放图和 allocator。

历史进程 23603 收到 SIGSEGV，当时容器的 core_pattern 指向容器内缺失的 apport。没有留存 core 或可访问的宿主内核日志，无法确认历史故障指令及线程栈。共享库覆盖是已验证的部署缺陷，历史 SIGSEGV 的唯一原因仍未确定。严格全量深解码用例在发现文本 ID 不同时按设计返回 1，独立退出压力测试使用内容已通过的用例并检查真实进程状态。

提交 `edc8b33` 的构建做了两组独立进程测试，每组一次预热加三次运行。原 24 条短回归的四个退出码为 [0,0,0,0]，8 秒音频生成 65 个 token 的四个退出码同为 [0,0,0,0]。安装器的旧 inode 覆写及新 inode 替换均用临时文件验证。

## 音频输入环境

这台赛题服务器的隔离基础解释器 /opt/conda/bin/python -I 查不到 soundfile 或 soxr，部署 venv 中 soundfile 为 0.14.0，libsndfile 为 1.2.2。系统 /usr/bin/ffmpeg 为 6.1.1，TorchCodec 0.6.0 实际加载 /opt/maca-3.10.2/ffmpeg/lib/libavcodec.so.58.134.100。两条路径使用不同 ABI。官方最终镜像的不可变标识和固定媒体素材尚未提供。

本地文件优先通过 libsndfile 读入，按单声道、目标采样率输出 float32。依赖缺失或解码被拒绝时调用 FFmpeg CLI 并检查退出码。WAV、FLAC、OGG、MP3 各自经过实际转码、主路径和强制备用路径测试，核对声道、采样数、基频、幅度与有限值。此测试覆盖本地文件输入。

## 复现

从服务器 /data/gemma4-c550/src 执行。reference128.json 与 final128.json 保留每条完整输入和生成 ID。

```sh
source ../activate.sh
r=../logs/deep-validation
python test/models/gemma4/test_e2b_generation.py --extended --max-new-tokens 128 --reference --model "$MODEL" --results "$r/reference128.json"
python test/models/gemma4/test_e2b_generation.py --extended --max-new-tokens 128 --model "$MODEL" --results "$r/reference128.json" --actual "$r/observed.json"
python -m pytest -q test/models/gemma4/test_audio_decode.py
```
