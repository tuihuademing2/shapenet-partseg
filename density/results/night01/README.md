# CPU 验证集实验归档

[实验设计](../../night_cpu.md) · [全部 435 项结果](summary.csv) · [逐物体配对差值](paired_review.csv) · [O42 融合网络参数](gates.pt)

36 组实验均已完成，使用 1,814 件验证物体，覆盖 16 类。跨七档密度比较时请筛选 `queries=256`。配对表中的差值为方法减去参照方法，单位为百分点。多模型比较先对同一物体的三个种子取均值，再按物体重采样 3,000 次。门控网络仅使用 O42。

归档未包含原始逐物体缓存。若要单独复跑早期的 `density.beta_val_cpu`，可将 [预实验配置](../pilot_config.json) 复制到本地空目录 `runs/density_pilot01/` 下并命名为 `config.json`。
