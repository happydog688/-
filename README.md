# 邮件管理系统（邮件小助手）

## 1. 项目简介
本项目是一个基于 Flask + SQLAlchemy 的邮件管理系统，包含：
- 用户登录/注册
- 收件箱、发件箱、删除/恢复邮件
- 邮件详情查看（收件/发件）
- AI 能力：Agent 会话（写信、改写、搜索、查看详情、发送前确认）
- RAG（邮件相似检索，用于智能回复/增强上下文）

LLM 接入使用 DeepSeek（通过 LangChain 的 `ChatOpenAI`，兼容 DeepSeek API）。

## 2. 技术栈
- Web：Flask
- 数据库：SQLAlchemy（`models.py`）
- LLM：LangChain + DeepSeek（`ai_response.py`）
- Agent：LangChain Tools / tool_calls 协议（`agent/` 目录）
- RAG：LangChain Retriever + 向量存储（在 `rag_service.py` / `agent/retrievers.py` 中实现）

## 3. 系统目录（核心文件）
- `app.py`：创建 Flask 应用、初始化数据库、注册蓝图
- `routes.py`：页面路由与主蓝图入口（并注册拆分后的 Agent/RAG/AI 路由）
- `models.py`：数据表模型（`Contact`、`Email`、`MailRecipient`）
- `agent_api_routes.py`：Agent/RAG/AI 相关 API 路由注册模块（把路由从 routes.py 拆出去）
- `ai_response.py`：通用 AI 调用封装（DeepSeek + LangChain）
- `agent/`（重点）
  - `agent/agent.py`：Agent 主逻辑（tool_calls 协议处理、工具执行编排、消息生成）
  - `agent/tools.py`：工具 schema（`TOOL_SCHEMAS`）+ 工具结果数据结构（`ToolResult`）
  - `agent/chains.py`：LLM 链（写信、改写、意图识别等）
  - `agent/memory.py`：对话记忆 + 草稿 pending_email
  - `agent/prompts.py`：Agent 系统提示词、写信/改写提示词、兼容模板入口
  - `agent/retrievers.py`：RAG 检索器抽象（供 Agent 使用）

## 4. Agent 功能重点（用户可见能力）
Agent 通过 `POST /agent/chat` 与前端对话，核心能力包括：

1. 写邮件草稿
- 用户描述写信意图后，Agent 调用工具 `compose_email`
- 后端把生成结果放入接口返回的 `data.draft`
- 前端会展示“草稿区卡片”，支持：
  - 复制草稿
  - 继续修改
  - 立即发送（输入收件人邮箱后触发发送）

2. 修改草稿
- 用户输入“请帮我修改这封草稿：...”
- Agent 调用工具 `modify_email`
- 修改后的草稿同样返回 `data.draft`，并刷新草稿卡片

3. 搜索邮件
- 用户输入“搜索邮件：主题/关键词 ...”
- Agent 调用 `search_emails`
- 返回 `data.emails`（前端可用于展示列表/摘要）

4. 查看邮件详情（按邮件 ID）
- 支持用户“打开邮件ID为 X”
- Agent 调用 `view_email`，读取邮件正文与元信息并返回给前端

5. 发送邮件
- 发送前通常需要草稿准备与用户确认收件人邮箱
- 草稿发送成功后会清空 `pending_email`

> 重要实现说明：  
> Agent 的“schema 声明”在 `agent/tools.py`，而“真实业务执行（读写数据库）”在 `agent/agent.py` 中通过 `agent_tools.execute_tool` 调用集中实现。

## 5. API 说明（与前端交互）
### 5.1 Agent 对话
- `POST /agent/chat`
  - 入参：`{ "message": "用户输入" }`
  - 出参：
    - `status`: `success` / `error`
    - `message`: 助手自然语言回复
    - `tool_used`: 调用过的工具名（可用于调试/展示）
    - `data`（可选）：
      - 写信/改写：`{ "draft": "邮件正文..." }`
      - 搜索：`{ "emails": [ ... ] }`
      - 查看详情：`{ "email_detail": { ... } }`

### 5.2 Agent 工具与会话管理
- `GET /agent/tools`：返回可用工具 schema
- `POST /agent/clear_history`：清空当前用户 Agent 对话历史

### 5.3 RAG 接口（智能回复增强）
- `POST /rag/index`：为用户建立索引
- `POST /rag/search`：相似邮件检索
- `GET /rag/stats`：索引统计

### 5.4 额外 AI 接口
- `POST /ai/smart_reply/<int:eid>`：基于 RAG 生成智能回复
- `POST /ai/compose`：旧版/补充写信接口（当前由 `agent/prompts.py` 兼容模板支持）

## 6. 运行方式（开发）
1. 配置环境变量（`.env`）：
   - `DEEPSEEK_API_KEY`
   - `OPENAI_API_BASE`（DeepSeek 兼容 base_url）
   - `DEEPSEEK_MODEL`
2. 启动应用：
   - `python app.py`
3. 浏览器访问：
   - 登录后进入系统首页与 AI 智能助手面板。

## 7. 维护建议
- Agent 路由已拆到 `agent_api_routes.py`，减少 `routes.py` 复杂度
- 提示词入口收敛到 `agent/prompts.py`（避免维护两套 Prompt）
- 工具 schema（`agent/tools.py`）与工具执行（`agent_tools.py`/`agent/agent.py`）职责明确，便于后续继续重构

## 8. 子Agent

为提高可维护性，Agent 的工具执行逻辑已拆成一个主 Agent + 两个子Agent：

- `agent/subagents.py`：实现 `ComposeSubAgent`（负责撰写/修改/发送）和 `MailOpsSubAgent`（负责检索/查看/删除/统计）。见 [agent/subagents.py](agent/subagents.py).
- `agent/agent.py`：主 Agent 现在会在 `_execute_tool` 中把工具调用委派给子Agent，未命中的工具仍回退到 `agent_tools.execute_tool`。见 [agent/agent.py](agent/agent.py).