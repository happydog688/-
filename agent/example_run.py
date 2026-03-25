"""
agent/example_run.py

示例脚本：展示如何以编程方式使用主 Agent 与两个子 Agent 的工具调用接口。

注意：此脚本演示调用链与工具委派流程，运行时可能依赖数据库或模型配置。
在没有完整运行环境时，脚本会捕获异常并打印错误信息以供调试参考。
"""
from agent.agent import AgentService


def run_examples(user_id: int = 1):
    agent = AgentService.get_agent(user_id)

    print("== 示例：搜索邮件 ==")
    try:
        res = agent._execute_tool("search_emails", {"query": "测试"})
        print(res)
    except Exception as e:
        print("搜索邮件示例出错：", e)

    print("\n== 示例：获取统计 ==")
    try:
        res = agent._execute_tool("get_statistics", {})
        print(res)
    except Exception as e:
        print("获取统计示例出错：", e)

    print("\n== 示例：生成草稿（compose）==")
    try:
        res = agent._execute_tool("compose_email", {"intent": "请假两天", "recipient": "李雷", "recipient_type": "同事", "tone": "formal"})
        print(res)
    except Exception as e:
        print("生成草稿示例出错：", e)

    print("\n== 示例：删除邮件（按关键词） ==")
    try:
        res = agent._execute_tool("delete_email", {"query": "垃圾邮件"})
        print(res)
    except Exception as e:
        print("删除邮件示例出错：", e)


if __name__ == "__main__":
    run_examples(1)
