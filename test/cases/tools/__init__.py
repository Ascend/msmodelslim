#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""测试工具包：验收类工具模块归集于此，不入生产注册面（issue #216 评审拍板 D3）。

- ``activation_collector_tool``：激活采集验收工具（CLI 端到端验收载体），
  使用方式见 ``test_acceptance_scenarios`` 与 ``issue216测试场景.md`` 附录；
- ``configs/``：验收场景 yaml（CLI ``--config_path`` 指向此处）。

注意：工具模块经 ``QABCRegistry`` 注册，须与 CLI 同进程 import 后
``type: activation_collector`` 才可解析。
"""
