from flask_app import app, db, User
import hashlib

with app.app_context():
    # Check if admin already exists
    existing = User.query.filter_by(username='admin').first()
    if existing:
        print('⚠️ Admin user already exists!')
        print(f'   Username: admin')
        print(f'   Password: admin123')
    else:
        admin = User(
            username='admin',
            password=hashlib.md5('admin123'.encode()).hexdigest()
        )
        db.session.add(admin)
        db.session.commit()
        print('✅ Admin created successfully!')
        print('   Username: admin')
        print('   Password: admin123')
        print('\n🔐 You can now login at: http://127.0.0.1:5000/login')