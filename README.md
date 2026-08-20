# AstrBot 群聊搭子

这是一个面向 QQ 群聊的 AstrBot 插件。它不会把每条群消息都当成在叫机器人，而是先结合最近对话判断发言对象，再选择：

- `reply`：群友虽然没有显式唤醒，但正在接机器人说话，应该回复。
- `interject`：群友彼此在聊，但机器人此刻确实能自然贡献一句，可以低频插话。
- `ignore`：普通群友对话、情绪表达或插入会尴尬，保持沉默。

正式回复仍走 AstrBot 的正常 Agent 流程，会沿用当前会话模型、人设和上下文。插件还会显式挂载已启用的 Anysearch 工具，让模型遇到时新话题、陌生梗、新闻或版本信息时可以先查再接话。

## 安装

将整个目录作为插件仓库放入：

```text
AstrBot/data/plugins/astrbot_plugin_groupmate
```

也可以直接克隆：

```bash
cd AstrBot/data/plugins
git clone https://github.com/haoyukj/astrbot_plugin_groupmate.git
```

然后在 AstrBot WebUI 中重载插件。

建议同时安装并启用：

- [astrbot_plugin_anysearch](https://github.com/AgIzT/astrbot_plugin_anysearch)

插件没有第三方 Python 依赖。支持 OneBot v11（NapCat 等）、QQ 官方机器人 WebSocket 和 QQ 官方机器人 Webhook。

## 推荐配置

1. 在 `bot_aliases` 填机器人常用称呼，例如 `小闲闲`、`闲闲`。
2. 测试阶段先只把一个群号放入 `group_whitelist`。
3. 关闭 AstrBot 自带的“概率主动回复”，避免它与本插件分别做一次主动回复判定。
4. `classifier_provider_id` 可选一个便宜、快速、中文语境理解好的模型；留空就使用群聊当前模型。
5. 打开 `log_decisions` 观察几天，再微调门槛。

一组偏稳妥的默认值已经写入配置：

- 对象判定置信度：`0.68`
- 插话置信度：`0.84`
- 适合插话后实际开口概率：`0.35`
- 插话冷却：`90` 秒

误抢话较多时，提高 `interject_confidence`、降低 `interject_probability` 或加长 `interject_cooldown_seconds`。漏掉隐式点名时，补充 `bot_aliases`，再酌情降低 `reply_confidence`。

## 工作方式

```text
QQ群消息
  -> 记录最近群聊（包含说话人、@、引用关系）
  -> 对象判定模型输出严格 JSON
  -> 置信度、概率与冷却策略二次把关
  -> 需要开口时进入 AstrBot 正常 Agent 流程
  -> 必要时由模型调用 Anysearch
  -> 按“短、自然、贴语境”的群聊规则回复
```

明确 `@机器人` 或唤醒词仍由 AstrBot 原生流程处理，本插件不会再发起第二次回复；但“去人机味”规则同样会应用到那次原生回复。引用机器人消息、叫机器人昵称但没有触发唤醒时，则由本插件判断。

## Anysearch 行为

插件会从 AstrBot 的全局工具管理器中寻找并挂载：

- `anysearch_search`
- `anysearch_extract`
- `anysearch_batch_search`

如果 Anysearch 未安装、未加载或工具被停用，插件仍可工作，只是正式回复没有这三个联网工具。普通闲聊不会强制搜索；遇到陌生或时效性内容时，提示词会要求模型优先搜索，并把结果自然融入一句群聊回复，而不是输出生硬的资料汇总。

## 成本、隐私与边界

- 为了识别聊天对象，每条进入监听的普通群消息会产生一次对象判定模型调用。可将 `listen_probability` 从 `1.0` 调低来减少调用量。
- 最近群聊文本会发送给所选的 LLM 提供商做判断；需要联网时，检索词会发送给 Anysearch。不要在敏感群启用。
- 插件选择“宁可漏回，也不要乱插话”：判定失败、超时或输出格式错误时一律保持沉默。
- 当前版本只理解文本、@ 和引用关系；图片等非文本内容会作为占位符参与上下文，不做图像语义识别。

## 开发与测试

```bash
python -m unittest discover -s tests -v
python -m compileall -q .
ruff check .
```

核心判定策略放在无 AstrBot 依赖的 `decision.py` 中，方便独立测试。
