"""
Mock 烟雾测试：注入最小化的 langchain 模块和 ChatOpenAI，加载主 Agent/子 Agent，使用伪 executor 验证委派逻辑。

运行方式：
    python agent/mock_smoke_test.py
"""
import sys
import types


def make_mock_langchain():
    # langchain_core.messages
    msgs = types.SimpleNamespace()
    class _Msg:
        def __init__(self, content=None, tool_calls=None):
            self.content = content
            self.tool_calls = tool_calls or []
    msgs.HumanMessage = _Msg
    msgs.AIMessage = _Msg
    msgs.SystemMessage = _Msg
    msgs.ToolMessage = _Msg

    # langchain_core.prompts
    prompts = types.SimpleNamespace()
    class ChatPromptTemplate:
        @staticmethod
        def from_messages(messages):
            return ChatPromptTemplate()

        @staticmethod
        def from_template(t):
            return ChatPromptTemplate()

        def __or__(self, other):
            return self

        def __rshift__(self, other):
            return self

        def invoke(self, *args, **kwargs):
            return ""

    prompts.ChatPromptTemplate = ChatPromptTemplate
    prompts.MessagesPlaceholder = object

    # langchain_core.output_parsers
    output_parsers = types.SimpleNamespace()
    class StrOutputParser:
        pass

    class JsonOutputParser:
        pass

    output_parsers.StrOutputParser = StrOutputParser
    output_parsers.JsonOutputParser = JsonOutputParser

    # langchain_core.runnables
    runnables = types.SimpleNamespace()
    class RunnablePassthrough: pass
    class RunnableLambda: pass
    runnables.RunnablePassthrough = RunnablePassthrough
    runnables.RunnableLambda = RunnableLambda

    return msgs, prompts, output_parsers, runnables


def make_mock_langchain_openai():
    class MockLLM:
        def __init__(self, *args, **kwargs):
            pass

        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            # return object with .content
            class R:
                def __init__(self):
                    self.content = "[MOCK RESPONSE]"
                    self.tool_calls = []
            return R()

        def with_structured_output(self, schema):
            return self

    class ChatOpenAI:
        def __init__(self, *args, **kwargs):
            self.llm = MockLLM()

        def invoke(self, messages):
            return self.llm.invoke(messages)

        def bind_tools(self, tools):
            return self.llm.bind_tools(tools)

    return ChatOpenAI


def inject_mocks():
    msgs, prompts, output_parsers, runnables = make_mock_langchain()
    sys.modules['langchain_core'] = types.ModuleType('langchain_core')
    sys.modules['langchain_core.messages'] = types.SimpleNamespace(**{
        'HumanMessage': msgs.HumanMessage,
        'AIMessage': msgs.AIMessage,
        'SystemMessage': msgs.SystemMessage,
        'ToolMessage': msgs.ToolMessage,
    })
    sys.modules['langchain_core.prompts'] = types.SimpleNamespace(**{
        'ChatPromptTemplate': prompts.ChatPromptTemplate,
        'MessagesPlaceholder': prompts.MessagesPlaceholder,
    })
    sys.modules['langchain_core.output_parsers'] = types.SimpleNamespace(**{
        'StrOutputParser': output_parsers.StrOutputParser,
        'JsonOutputParser': output_parsers.JsonOutputParser,
    })
    sys.modules['langchain_core.runnables'] = types.SimpleNamespace(**{
        'RunnablePassthrough': runnables.RunnablePassthrough,
        'RunnableLambda': runnables.RunnableLambda,
    })

    # langchain_openai
    sys.modules['langchain_openai'] = types.ModuleType('langchain_openai')
    sys.modules['langchain_openai'].ChatOpenAI = make_mock_langchain_openai()


def run_test():
    inject_mocks()

    # Now import subagents directly from file to avoid package import issues
    import importlib.util
    import pathlib
    subagents_path = pathlib.Path(__file__).resolve().parent / 'subagents.py'
    spec = importlib.util.spec_from_file_location('subagents_mock', str(subagents_path))
    subagents_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(subagents_mod)
    ComposeSubAgent = getattr(subagents_mod, 'ComposeSubAgent')
    MailOpsSubAgent = getattr(subagents_mod, 'MailOpsSubAgent')

    # Mock memory and chain
    class MockMemory:
        def __init__(self):
            self._pending = {}

        def set_pending_email(self, draft, subject):
            self._pending = {'draft': draft, 'subject': subject}

        def get_pending_email(self):
            return self._pending

        def clear_pending_email(self):
            self._pending = {}

    class MockChain:
        class _C:
            def invoke(self, *args, **kwargs):
                class R:
                    success = True
                    output = "【主题】测试主题\n这是一封测试邮件。\n\n测试落款"
                    data = {'draft': output}
                return R()

        def __init__(self):
            self.compose_chain = self._C()
            self.modify_chain = self._C()

    def mock_executor(name, uid, **kwargs):
        # Return canned results
        if name == 'search_emails':
            return {'success': True, 'data': [{'eid': 1, 'title': '测试邮件', 'is_deleted': False}]}
        if name == 'get_email_statistics':
            return {'success': True, 'data': {'unread_count': 2, 'sent_count': 5, 'received_count': 10}}
        if name == 'send_email':
            return {'success': True}
        if name == 'get_email_detail':
            return {'success': True, 'data': {'eid': kwargs.get('email_id', 1), 'title': '详情标题', 'content': '正文', 'type': 'received', 'sender_email': 'a@b.com', 'recipient_emails': [], 'create_time': '2026-03-25'}}
        return {'success': False, 'error': 'unknown'}

    mem = MockMemory()
    chain = MockChain()

    compose = ComposeSubAgent(user_id=1, memory=mem, chain=chain, tools_executor=mock_executor)
    mailops = MailOpsSubAgent(user_id=1, memory=mem, chain=chain, tools_executor=mock_executor)

    print('--- Compose: compose_email ---')
    r1 = compose.execute('compose_email', {'intent': '请假两天', 'recipient': '李雷', 'tone': 'formal'})
    print(r1)

    print('--- Compose: modify_email (no draft expected) ---')
    r2 = compose.execute('modify_email', {'modification': '请更正式一点'})
    print(r2)

    print('--- MailOps: search_emails ---')
    r3 = mailops.execute('search_emails', {'query': '测试'})
    print(r3)

    print('--- MailOps: get_statistics ---')
    r4 = mailops.execute('get_statistics', {})
    print(r4)


if __name__ == '__main__':
    run_test()
