# routes.py
from flask import request, jsonify, render_template, url_for, redirect, session, Blueprint
from models import Contact, db, Email, MailRecipient
from datetime import datetime
from ai_response import AIResponse
from werkzeug.security import generate_password_hash, check_password_hash
import imaplib
import email
from email.header import decode_header
from sqlalchemy import extract, func
from agent_api_routes import register_agent_api_routes

main_bp = Blueprint('main', __name__)
ai_response = AIResponse()

# 主页面
@main_bp.route('/')
def index():
    return render_template('login.html')

@main_bp.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        email = request.form['email']
        cellphone = request.form['cellphone']
        address = request.form['address']

        if Contact.query.filter_by(username=username).first() is not None:
            return jsonify({'message': '用户名已存在'}), 400
        if Contact.query.filter_by(email=email).first() is not None:
            return jsonify({'message': '电子邮箱已注册'}), 400

        hashed_password = generate_password_hash(password, method='pbkdf2:sha256')
        new_user = Contact(username=username, password=hashed_password, email=email, cellphone=cellphone, address=address)
        db.session.add(new_user)
        db.session.commit()
        return jsonify({'message': '注册成功'}), 200
    else:
        return render_template('register.html')


# 用户登录
@main_bp.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        # 查询 User 表以验证用户名和密码
        user = Contact.query.filter_by(username=username).first()
        if (user and check_password_hash(user.password, password)) or (user and user.password == password):
            # 用户名和密码验证成功后，查询 Contact 表以获取 uid
            contact = Contact.query.filter_by(username=username).first()
            if contact:
                # 将用户的 uid 存储在 session 中以便后续使用
                session['user_id'] = contact.uid
                return redirect(url_for('main.dashboard'))
            else:
                return redirect(url_for('main.login', error='找不到对应的联系信息'))
        else:
            return redirect(url_for('main.login', error='用户名或密码错误'))
    else:
        error = request.args.get('error')
        return render_template('login.html', error=error)

@main_bp.route('/dashboard')
def dashboard():
    # 确保用户已登录
    if 'user_id' not in session:
        return redirect(url_for('main.login'))
    return render_template('dashboard.html')


# 发送邮件
@main_bp.route('/send_email', methods=['GET', 'POST'])
def send_email():
    if request.method == 'POST':
        current_user_id = session.get('user_id')
        if not current_user_id:
            return jsonify({'status': 'error', 'message': '用户未登录'}), 401

        sender_contact = Contact.query.filter_by(uid=current_user_id).first()
        if not sender_contact:
            return jsonify({'status': 'error', 'message': '找不到发件人的联系信息'}), 404

        receiver_email = request.form['receiver']
        cc_emails = request.form.get('cc', '')  # 获取抄送人
        subject = request.form['subject']
        body = request.form['body']

        receiver_contact = Contact.query.filter_by(email=receiver_email).first()
        if not receiver_contact:
            return jsonify({'status': 'error', 'message': '找不到收件人的联系信息'}), 404

        # 查询最大的eid值
        max_eid = db.session.query(db.func.max(Email.eid)).scalar()
        new_eid = (max_eid or 0) + 1

        new_email = Email(
            eid=new_eid,
            title=subject, 
            uid=current_user_id, 
            textbody=body
        )
        db.session.add(new_email)
        db.session.flush()

        # 添加收件人
        new_recipient = MailRecipient(eid=new_email.eid, uid=receiver_contact.uid, is_cc=False)
        db.session.add(new_recipient)

        # 处理抄送人
        if cc_emails:
            cc_list = [email.strip() for email in cc_emails.split(',') if email.strip()]
            for cc_email in cc_list:
                cc_contact = Contact.query.filter_by(email=cc_email).first()
                if cc_contact:
                    cc_recipient = MailRecipient(eid=new_email.eid, uid=cc_contact.uid, is_cc=True)
                    db.session.add(cc_recipient)

        db.session.commit()

        return jsonify({'status': 'success'}), 200
    else:
        success = request.args.get('success')
        return render_template('send_email.html', success=success)
    
#查看收件箱
@main_bp.route('/inbox')
def inbox():
    if 'user_id' not in session:
        return redirect(url_for('main.login'))
        
    current_user_id = session.get('user_id')
    
    # 获取搜索参数
    year = request.args.get('year', type=int)
    month = request.args.get('month', type=int)
    title = request.args.get('title', '')
    
    # 构建基础查询
    base_query = db.session.query(
        Email,
        Contact.email.label('sender_email'),
        MailRecipient.is_read
    ).join(
        Contact, Contact.uid == Email.uid
    ).join(
        MailRecipient, MailRecipient.eid == Email.eid
    ).filter(
        MailRecipient.uid == current_user_id,
        MailRecipient.is_deleted == False
    )
    
    # 应用搜索过滤
    if year:
        base_query = base_query.filter(extract('year', Email.create_time) == year)
    if month:
        base_query = base_query.filter(extract('month', Email.create_time) == month)
    if title:
        base_query = base_query.filter(Email.title.ilike(f'%{title}%'))
    
    # 获取邮件列表
    results = base_query.order_by(Email.create_time.desc()).all()
    
    # 获取未读邮件数量
    unread_count = MailRecipient.query.filter_by(
        uid=current_user_id,
        is_read=False,
        is_deleted=False
    ).count()
    
    # 处理查询结果
    emails = []
    for email, sender_email, is_read in results:
        emails.append({
            'eid': email.eid,
            'title': email.title,
            'create_time': email.create_time,
            'sender_email': sender_email,
            'is_read': is_read
        })
    
    return render_template('inbox.html', 
                         emails=emails,
                         unread_count=unread_count)

#查看接收的邮件内容
@main_bp.route('/view_email/<int:eid>')
def view_email(eid):
    if 'user_id' not in session:
        return redirect(url_for('main.login'))

    current_user_id = session.get('user_id')
    
    # 获取邮件信息和发件人邮箱
    email_data = db.session.query(
        Email,
        Contact.email.label('sender_email')
    ).join(
        Contact, Contact.uid == Email.uid  # 关联发件人
    ).filter(
        Email.eid == eid
    ).first_or_404()
    
    # 标记邮件为已读
    mail_recipient = MailRecipient.query.filter_by(
        eid=eid,
        uid=current_user_id
    ).first()
    
    if mail_recipient and not mail_recipient.is_read:
        mail_recipient.is_read = True
        db.session.commit()

    # 构建邮件数据
    email_info = {
        'eid': email_data.Email.eid,
        'title': email_data.Email.title,
        'create_time': email_data.Email.create_time,
        'textbody': email_data.Email.textbody,
        'sender_email': email_data.sender_email
    }

    return render_template('view_email.html', email=email_info)

#查看已发送邮件内容
@main_bp.route('/view_email2/<int:eid>')
def view_email2(eid):
    if 'user_id' not in session:
        return redirect(url_for('main.login'))

    # 获取邮件信息
    email = Email.query.get_or_404(eid)
    
    # 获取收件人（非抄送）
    recipients = db.session.query(Contact.email).join(
        MailRecipient, MailRecipient.uid == Contact.uid
    ).filter(
        MailRecipient.eid == eid,
        MailRecipient.is_cc == False
    ).all()
    
    # 获取抄送人
    cc_recipients = db.session.query(Contact.email).join(
        MailRecipient, MailRecipient.uid == Contact.uid
    ).filter(
        MailRecipient.eid == eid,
        MailRecipient.is_cc == True
    ).all()

    # 构建邮件数据
    email_info = {
        'eid': email.eid,
        'title': email.title,
        'create_time': email.create_time,
        'textbody': email.textbody,
        'recipient_emails': [r[0] for r in recipients],
        'cc_emails': [r[0] for r in cc_recipients]
    }

    return render_template('view_email2.html', email=email_info)

#查看已发送邮件
@main_bp.route('/sent_emails')
def sent_emails():
    if 'user_id' not in session:
        return redirect(url_for('main.login'))
    
    current_user_id = session.get('user_id')
    
    # 获取搜索参数
    year = request.args.get('year', type=int)
    month = request.args.get('month', type=int)
    title = request.args.get('title', '')
    
    # 构建基础查询
    query = db.session.query(
        Email,
        func.group_concat(Contact.email).label('recipient_emails')
    ).join(
        MailRecipient, Email.eid == MailRecipient.eid
    ).join(
        Contact, MailRecipient.uid == Contact.uid
    ).filter(
        Email.uid == current_user_id,
        Email.is_deleted == False
    ).group_by(Email.eid)
    
    # 应用搜索过滤
    if year:
        query = query.filter(extract('year', Email.create_time) == year)
    if month:
        query = query.filter(extract('month', Email.create_time) == month)
    if title:
        query = query.filter(Email.title.ilike(f'%{title}%'))
    
    # 获取邮件列表并按时间倒序排序
    results = query.order_by(Email.create_time.desc()).all()
    
    # 处理查询结果
    emails = []
    for email, recipient_emails in results:
        # 将收件人邮箱字符串转换为列表
        recipient_list = recipient_emails.split(',') if recipient_emails else []
        
        emails.append({
            'eid': email.eid,
            'title': email.title,
            'create_time': email.create_time,
            'recipient_emails': recipient_list
        })
    
    return render_template('sent_emails.html', emails=emails)

#编辑邮件
@main_bp.route('/edit_email/<int:eid>', methods=['GET', 'POST'])
def edit_email(eid):
    # 确保用户已登录
    if 'user_id' not in session:
        return jsonify({'message': '用户未登录'}), 401

    email = Email.query.get_or_404(eid)
    if request.method == 'POST':
        email.title = request.form['title']
        email.textbody = request.form['body']
        email.create_time = datetime.utcnow()
        db.session.commit()
        return redirect(url_for('main.sent_emails'))
    return render_template('edit_email.html', email=email)

#删除邮件
@main_bp.route('/delete_email/<int:eid>', methods=['POST'])
def delete_email(eid):
    if 'user_id' not in session:
        return jsonify({'message': '用户未登录'}), 401
        
    current_user_id = session.get('user_id')
    
    # 查找邮件
    email = Email.query.filter_by(
        eid=eid,
        uid=current_user_id  # 确保是当前用户发送的邮件
    ).first_or_404()
    
    # 标记为已删除
    email.is_deleted = True
    db.session.commit()
    
    # 重定向到已发送邮件列表
    return redirect(url_for('main.sent_emails'))

#删除接收的邮件
@main_bp.route('/delete_recieved_email/<int:eid>', methods=['POST'])
def delete_recieved_email(eid):
    if 'user_id' not in session:
        return jsonify({'message': '用户未登录'}), 401
        
    current_user_id = session.get('user_id')
    
    # 查找收件记录
    mail_recipient = MailRecipient.query.filter_by(
        eid=eid,
        uid=current_user_id
    ).first_or_404()
    
    # 标记收件记录为已删除
    mail_recipient.is_deleted = True
    db.session.commit()
    
    return redirect(url_for('main.inbox'))

# 查看已删除邮件
@main_bp.route('/deleted_emails')
def deleted_emails():
    if 'user_id' not in session:
        return jsonify({'message': '用户未登录'}), 401
        
    current_user_id = session.get('user_id')
    
    # 获取已删除的发送邮件
    deleted_sent = Email.query.filter_by(
        uid=current_user_id,
        is_deleted=True
    ).all()
    
    # 获取已删除的收到的邮件
    deleted_received = Email.query.join(MailRecipient).filter(
        MailRecipient.uid == current_user_id,
        MailRecipient.is_deleted == True
    ).all()
    
    # 处理邮件信息
    all_deleted_emails = []
    
    # 处理发送的已删除邮件
    for email in deleted_sent:
        all_deleted_emails.append({
            'eid': email.eid,
            'title': email.title,
            'create_time': email.create_time,
            'type': 'sent'  # 标记为发送的邮件
        })
    
    # 处理接收的已删除邮件
    for email in deleted_received:
        all_deleted_emails.append({
            'eid': email.eid,
            'title': email.title,
            'create_time': email.create_time,
            'type': 'received'  # 标记为接收的邮件
        })
    
    return render_template('deleted_emails.html', emails=all_deleted_emails)

# 恢复已删除邮件
@main_bp.route('/restore_email/<int:eid>', methods=['POST'])
def restore_email(eid):
    if 'user_id' not in session:
        return jsonify({'message': '用户未登录'}), 401
        
    current_user_id = session.get('user_id')
    
    # 检查是否是发送的邮件
    email = Email.query.get_or_404(eid)
    if email.uid == current_user_id:
        email.is_deleted = False
        db.session.commit()
        return redirect(url_for('main.deleted_emails'))
    
    # 检查是否是接收的邮件
    mail_recipient = MailRecipient.query.filter_by(
        eid=eid,
        uid=current_user_id
    ).first_or_404()
    
    # 恢复接收的邮件
    mail_recipient.is_deleted = False
    db.session.commit()
    
    return redirect(url_for('main.deleted_emails'))

# 永久删除邮件
@main_bp.route('/permanent_delete_email/<int:eid>', methods=['POST'])
def permanent_delete_email(eid):
    # 确保用户已登录
    if 'user_id' not in session:
        return jsonify({'message': '用户未登录'}), 401
    email = Email.query.get_or_404(eid)
    
    # 查询并删除所有关联的MailRecipient记录
    mail_recipients = MailRecipient.query.filter_by(eid=eid).all()
    for recipient in mail_recipients:
        db.session.delete(recipient)

    # 从数据库中永久删除邮件
    db.session.delete(email)
    db.session.commit()
    
    return redirect(url_for('main.deleted_emails'))


#自动回复
@main_bp.route('/ai_reply/<int:eid>', methods=['GET'])
def ai_reply(eid):
    if 'user_id' not in session:
        return redirect(url_for('main.login'))
    email = Email.query.get_or_404(eid)
    ai_reply_content = ai_response.get_response(email.textbody)
    return render_template('ai_reply.html', original_email=email, ai_reply=ai_reply_content)

#发送自动回复邮件
@main_bp.route('/send_ai_reply/<int:eid>', methods=['POST'])
def send_ai_reply(eid):
    if 'user_id' not in session:
        return redirect(url_for('main.login'))
    original_email = Email.query.get_or_404(eid)
    ai_reply = request.form['ai_reply']
    
    # 创建并保存AI回复邮件
    current_user_id = session.get('user_id')
    new_email = Email(title=f"Re: {original_email.title}", uid=current_user_id, textbody=ai_reply)
    db.session.add(new_email)
    db.session.flush()
    new_recipient = MailRecipient(eid=new_email.eid, uid=original_email.uid)
    db.session.add(new_recipient)
    db.session.commit()

    return redirect(url_for('main.inbox'))

# AI辅助生成
@main_bp.route('/ai_generate_email', methods=['POST'])
def ai_generate_email():
    data = request.get_json()
    prompt = data.get('prompt')
    
    # 使用AI模型生成邮件内容
    ai_reply_content = ai_response.assist_write(prompt)
    return jsonify({'emailContent': ai_reply_content})

# 导入其他邮箱邮件
@main_bp.route('/import_email', methods=['GET', 'POST'])
def import_email():
    if request.method == 'POST':
        email_address = request.form['email']
        password = request.form['password']
        
        try:
            with imaplib.IMAP4_SSL("imap.qq.com") as mail:
                mail.login(email_address, password)
                mail.select("inbox")
                
                # 获取所有邮件ID并限制为前10封
                status, messages = mail.search(None, "ALL")
                mail_ids = messages[0].split()[:10]  # 限制为前10封邮件
                
                emails = fetch_emails(mail, mail_ids)
                return render_template('view_imported_emails.html', emails=emails)

        except imaplib.IMAP4.error as e:
            return jsonify({"message": "邮箱验证失败，错误信息：" + str(e)})
        except Exception as e:
            return jsonify({"message": "发生错误，错误信息：" + str(e)})

    return render_template('import_email.html')

def decode_text(text, encodings):
    for encoding in encodings:
        try:
            return text.decode(encoding)
        except (UnicodeDecodeError, TypeError):
            continue
    return text.decode("utf-8", errors="ignore")  # 默认回退到UTF-8并忽略错误

def fetch_emails(mail, mail_ids):
    encodings = ["utf-8", "gbk", "iso-8859-1", "ascii"]
    emails = []
    for email_id in mail_ids:
        # 获取邮件内容
        status, msg_data = mail.fetch(email_id, "(RFC822)")
        raw_email = msg_data[0][1]
        
        # 尝试逐行解码
        email_message = email.message_from_bytes(raw_email)
        
        # 提取邮件内容
        subject, encoding = decode_header(email_message["Subject"])[0]
        if isinstance(subject, bytes):
            subject = decode_text(subject, encodings)
                
        from_ = email_message.get("From")
        body = ""
        
        if email_message.is_multipart():
            for part in email_message.walk():
                content_type = part.get_content_type()
                if "attachment" not in part.get("Content-Disposition", ""):
                    payload = part.get_payload(decode=True)
                    if payload:
                        body = payload.decode("utf-8", errors="ignore")
                        break
        else:
            payload = email_message.get_payload(decode=True)
            if payload:
                body = payload.decode("utf-8", errors="ignore")
        
        emails.append({"from": from_, "subject": subject, "body": body})
    return emails

def save_emails_to_db(emails):
    for email_data in emails:
        # 获取发送者邮箱地址和主题
        from_email = email_data['from']
        subject = email_data['subject']
        body = email_data['body']
        
        # 假设你有一个当前用户的 ID
        current_user_id = session.get('user_id')
        
        # 检查发送者是否在联系人表中
        sender_contact = Contact.query.filter_by(email=from_email).first()
        
        if not sender_contact:
            # 如果发送者不在联系人表中，则添加
            sender_contact = Contact(
                username=from_email.split('@')[0],  # 使用邮箱用户名作为联系人用户名
                email=from_email,
                password='',  # 或者你可以生成一个随机密码
                cellphone='',
                address=''
            )
            db.session.add(sender_contact)
            db.session.flush()  # 获取新的 UID
        
        # 添加邮件到 emails 表
        new_email = Email(
            title=subject,
            uid=current_user_id,
            textbody=body
        )
        db.session.add(new_email)
        db.session.flush()  # 获取新的 EID
        
        # 添加邮件收件人到 mail_recipients 表
        new_recipient = MailRecipient(
            eid=new_email.eid,
            uid=sender_contact.uid
        )
        db.session.add(new_recipient)
    
    db.session.commit()

# 删除发件箱中的邮件
@main_bp.route('/delete_sent_email/<int:eid>', methods=['POST'])
def delete_sent_email(eid):
    if 'user_id' not in session:
        return jsonify({'message': '用户未登录'}), 401
        
    current_user_id = session.get('user_id')
    email = Email.query.get_or_404(eid)
    
    # 确认是发件人在删除
    if email.uid != current_user_id:
        return jsonify({'message': '无权删除此邮件'}), 403
        
    # 标记邮件为已删除
    email.is_deleted = True
    db.session.commit()
    
    return redirect(url_for('main.sent_emails'))

# 删除收件箱中的邮件
@main_bp.route('/delete_received_email/<int:eid>', methods=['POST'])
def delete_received_email(eid):
    if 'user_id' not in session:
        return jsonify({'message': '用户未登录'}), 401
        
    current_user_id = session.get('user_id')
    
    # 查找收件记录
    mail_recipient = MailRecipient.query.filter_by(
        eid=eid,
        uid=current_user_id
    ).first_or_404()
    
    # 标记收件记录为已删除
    mail_recipient.is_deleted = True
    db.session.commit()
    
    return redirect(url_for('main.inbox'))

# 添加新的路由来获取未读邮件数量
@main_bp.route('/unread_count')
def unread_count():
    if 'user_id' not in session:
        return jsonify({'count': 0})
    
    current_user_id = session.get('user_id')
    
    # 查询未读邮件数量
    unread_count = Email.query.join(MailRecipient).filter(
        MailRecipient.uid == current_user_id,
        MailRecipient.is_read == False,  # 添加 is_read 字段到 MailRecipient 模型
        MailRecipient.is_deleted == False
    ).count()
    
    return jsonify({'count': unread_count})

# 注册拆分后的 Agent/RAG/AI 路由
register_agent_api_routes(main_bp)
