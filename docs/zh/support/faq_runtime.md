<!--Metadata
title: "FAQ - 运行与资源"
description: "运行与资源类问题的排查与解决；不覆盖安装、硬件、精度、部署问题。"
keywords: "Killed, OOM, NPU, 显存, 内存, 资源, 进程, dmesg"
-->

# 运行与资源 FAQ

> 本节覆盖 msModelSlim 运行与资源相关的常见问题。新增条目按 `1.`、`2.` 顺序在文末追加，并保持“问题现象 / 问题原因 / 解决方法 / 关联文档”的四段结构（段内小节编号依次为 `x.1`~`x.4`）。

## 1. 为什么我的程序会显示“Killed”并异常退出？

### 1.1 问题现象

在使用msModelSlim工具运行推理量化时，出现类似以下报错信息：

```text
Killed
...
[Error] TBE Subprocess[task_distribute] raise error[], main process disappeared!
...
```

### 1.2 问题原因

一般是进程被其他用户kill或抢占同一个NPU资源，或NPU显存不足、系统内存不足导致。

### 1.3 解决方法

先确认进程没有被其他用户kill或抢占NPU资源。若不存在资源抢占情况，可通过以下命令查看系统日志、监控系统内存并清理内存：

```shell
# dmesg查看被内核终止的进程或显存不足终止的进程
dmesg | grep -A 3 -B 1 -i "killed process\|oom-kill"

# 监控系统内存
watch free -h

# 清理缓存和内存，部分场景可能需要sudo权限
sync && echo 3 > /proc/sys/vm/drop_caches

# 停止所有python进程，部分场景可能需要sudo权限
pkill python
```

### 1.4 关联文档

量化所需的硬件与资源要求请参见《[安装指南](../install_guide/install_guide.md)》。

## 2. CPU 敏感层分析或量化为什么会卡住，并出现 OpenBLAS 线程告警？

### 2.1 现象

CPU 敏感层分析长时间停在 `model.layers.0` 附近，或 CPU 量化出现卡住、退出码 139、`Segmentation fault`，日志可能同时出现 OpenBLAS 的 `precompiled NUM_THREADS exceeded` 告警。

### 2.2 原因

PyTorch/OpenMP 的线程池会复用，默认可能按进程可见 CPU 数扩张。线程过多时会增加上下文切换和内存开销，并放大底层算子的并发风险。

### 2.3 处理方法

CLI 显式指定 `--device cpu` 时，msModelSlim 会在参数解析后、模型执行前设置 `OMP_NUM_THREADS`（未设置时默认为 32），并同步调用 `torch.set_num_threads()`：

- 未设置时默认使用 32。
- 已设置时完全保留用户值，例如 `OMP_NUM_THREADS=1024` 不会被改写。
- NPU 命令和普通 `import msmodelslim` 不修改该变量。
- 通过 Python API 调用时，请在启动解释器前自行设置 `OMP_NUM_THREADS`。
