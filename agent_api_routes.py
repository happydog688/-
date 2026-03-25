"""
Agent / RAG / AI 相关路由注册模块
将与 Agent 能力相关的接口从 routes.py 中拆分出来，便于维护。
"""

from flask import request, jsonify, session

from ai_response import AIResponse
from email_agent import AgentService
from models import Contact, db, Email
from rag_service import get_rag_service
from agent.prompts import PromptTemplates


def register_agent_api_routes(main_bp):
    """向主蓝图注册 Agent/RAG/AI 接口。"""

    @main_bp.route('/agent/chat', methods=['POST'])
    def agent_chat():
        """
        Agent 聊天接口
        接收用户自然语言输入，返回处理结果
        """
        if 'user_id' not in session:
            return jsonify({'status': 'error', 'message': '用户未登录'}), 401

        current_user_id = session.get('user_id')
        data = request.get_json()
        user_message = data.get('message', '')

        if not user_message:
            return jsonify({'status': 'error', 'message': '消息不能为空'}), 400

        try:
            result = AgentService.process_user_message(current_user_id, user_message)

            if result.need_clarification:
                return jsonify({
                    'status': 'success',
                    'message': result.clarification_question or result.message,
                    'need_clarification': True
                })

            response = {
                'status': 'success' if result.success else 'error',
                'message': result.message,
                'tool_used': result.tool_used,
                'need_clarification': False
            }

            if result.data:
                response['data'] = result.data if isinstance(result.data, dict) else str(result.data)

            return jsonify(response)

        except Exception as e:
            import traceback
            traceback.print_exc()
            return jsonify({
                'status': 'error',
                'message': '处理请求时发生错误，请稍后重试。',
                'detail': str(e)
            })

    @main_bp.route('/agent/clear_history', methods=['POST'])
    def agent_clear_history():
        """清空 Agent 对话历史"""
        if 'user_id' not in session:
            return jsonify({'status': 'error', 'message': '用户未登录'}), 401

        current_user_id = session.get('user_id')
        AgentService.remove_agent(current_user_id)
        return jsonify({'status': 'success', 'message': '对话历史已清空'})

    @main_bp.route('/agent/tools', methods=['GET'])
    def agent_get_tools():
        """获取 Agent 可用的工具列表"""
        from agent_tools import get_tool_definitions
        tools = get_tool_definitions()
        return jsonify({
            'status': 'success',
            'tools': tools
        })

    @main_bp.route('/rag/index', methods=['POST'])
    def rag_index_emails():
        """为当前用户建立邮件索引"""
        if 'user_id' not in session:
            return jsonify({'status': 'error', 'message': '用户未登录'}), 401

        current_user_id = session.get('user_id')
        rag_service = get_rag_service()
        count = rag_service.index_user_emails(current_user_id)

        return jsonify({
            'status': 'success',
            'message': f'已索引 {count} 封邮件',
            'indexed_count': count
        })

    @main_bp.route('/rag/search', methods=['POST'])
    def rag_search_emails():
        """RAG 邮件搜索接口"""
        if 'user_id' not in session:
            return jsonify({'status': 'error', 'message': '用户未登录'}), 401

        current_user_id = session.get('user_id')
        data = request.get_json()
        query = data.get('query', '')
        k = data.get('k', 5)
        min_similarity = data.get('min_similarity', 0.3)

        if not query:
            return jsonify({'status': 'error', 'message': '查询不能为空'}), 400

        rag_service = get_rag_service()
        results = rag_service.search_similar_emails(
            query=query,
            user_id=current_user_id,
            k=k,
            min_similarity=min_similarity
        )

        serialized_results = []
        for email in results:
            email_data = {
                'eid': email.get('eid'),
                'title': email.get('title'),
                'content': email.get('content', '')[:200] + '...' if len(email.get('content', '')) > 200 else email.get('content', ''),
                'similarity': email.get('similarity'),
                'type': email.get('type')
            }
            if email.get('type') == 'received':
                email_data['sender_email'] = email.get('sender_email')
            else:
                email_data['recipient_emails'] = email.get('recipient_emails', [])
            serialized_results.append(email_data)

        return jsonify({
            'status': 'success',
            'results': serialized_results,
            'count': len(serialized_results)
        })

    @main_bp.route('/rag/stats', methods=['GET'])
    def rag_get_stats():
        """获取 RAG 索引统计信息"""
        rag_service = get_rag_service()
        stats = rag_service.get_stats()

        return jsonify({
            'status': 'success',
            'stats': stats
        })

    @main_bp.route('/ai/smart_reply/<int:eid>', methods=['POST'])
    def ai_smart_reply(eid):
        """智能回复接口（使用 RAG 增强）"""
        if 'user_id' not in session:
            return jsonify({'status': 'error', 'message': '用户未登录'}), 401

        current_user_id = session.get('user_id')
        data = request.get_json() or {}
        style = data.get('style', 'formal')
        use_rag = data.get('use_rag', True)
        additional_instructions = data.get('additional_instructions', '')

        email_data = db.session.query(
            Email, Contact.email.label('sender_email'), Contact.username.label('sender_name')
        ).join(
            Contact, Contact.uid == Email.uid
        ).filter(
            Email.eid == eid
        ).first()

        if not email_data:
            return jsonify({'status': 'error', 'message': '邮件不存在'}), 404

        original_email, sender_email, sender_name = email_data

        context = ""
        if use_rag:
            rag_service = get_rag_service()
            rag_service.index_user_emails(current_user_id)
            context = rag_service.get_context_for_reply(
                original_email_content=original_email.textbody,
                sender_email=sender_email,
                user_id=current_user_id
            )

        ai = AIResponse()
        reply = ai.generate_reply_with_context(
            original_email={
                'sender_name': sender_name,
                'sender_email': sender_email,
                'title': original_email.title,
                'content': original_email.textbody
            },
            context=context,
            style=style,
            additional_instructions=additional_instructions
        )

        return jsonify({
            'status': 'success',
            'original_email': {
                'eid': original_email.eid,
                'title': original_email.title,
                'sender_name': sender_name,
                'sender_email': sender_email
            },
            'generated_reply': reply,
            'used_rag': use_rag and bool(context),
            'context_length': len(context)
        })

    @main_bp.route('/ai/compose', methods=['POST'])
    def ai_compose_email():
        """AI 辅助写信接口（使用 CoT）"""
        if 'user_id' not in session:
            return jsonify({'status': 'error', 'message': '用户未登录'}), 401

        data = request.get_json()
        intent = data.get('intent', '')
        recipient_type = data.get('recipient_type', 'colleague')
        key_points = data.get('key_points', [])
        tone = data.get('tone', 'formal')

        if not intent:
            return jsonify({'status': 'error', 'message': '请说明写信目的'}), 400

        ai = AIResponse()
        prompt = PromptTemplates.format_compose_prompt(
            intent=intent,
            recipient_type=recipient_type,
            key_points=key_points,
            tone=tone
        )

        generated_email = ai.get_response(prompt)

        return jsonify({
            'status': 'success',
            'generated_email': generated_email,
            'intent': intent,
            'tone': tone
        })
