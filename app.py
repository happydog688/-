from flask import Flask
from models import db
from routes import main_bp
from datetime import timedelta
import config

app = Flask(__name__, static_folder='static')
app.config.from_object(config.Config)
app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(minutes=30)
app.config['SESSION_COOKIE_SECURE'] = True

app.register_blueprint(main_bp)
db.init_app(app)

# 数据库迁移：添加is_cc字段
def migrate_database():
    with app.app_context():
        try:
            # 检查is_cc字段是否存在
            result = db.session.execute(db.text("SHOW COLUMNS FROM mail_recipients LIKE 'is_cc'"))
            if result.fetchone() is None:
                # 添加is_cc字段
                db.session.execute(db.text("ALTER TABLE mail_recipients ADD COLUMN is_cc BOOLEAN DEFAULT FALSE"))
                db.session.commit()
                print("数据库迁移完成：已添加is_cc字段")
        except Exception as e:
            print(f"数据库迁移检查: {e}")

if __name__ == '__main__':
    migrate_database()
    app.run(debug=True)