from flask import Flask, render_template, request, redirect, url_for, flash, session, jsonify
from flask_sqlalchemy import SQLAlchemy
from flask_mail import Mail, Message
from datetime import datetime, timedelta
import os
import torch
from PIL import Image
import cv2
import numpy as np
from torchvision import transforms
import hashlib
import tempfile
import secrets
from itsdangerous import URLSafeTimedSerializer

from model import DeepfakeDetector

app = Flask(__name__)
app.secret_key = 'your-secret-key-here-change-it'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///detection.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024

app.config['MAIL_SERVER'] = 'smtp.gmail.com'
app.config['MAIL_PORT'] = 587
app.config['MAIL_USE_TLS'] = True
app.config['MAIL_USERNAME'] = 'pratisthasharma625@gmail.com'
app.config['MAIL_PASSWORD'] = 'mqxphjwildmdmlqx'
app.config['MAIL_DEFAULT_SENDER'] = 'pratisthasharma625@gmail.com'

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('static', exist_ok=True)

db = SQLAlchemy(app)
mail = Mail(app)
serializer = URLSafeTimedSerializer(app.secret_key)

class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=True)
    reset_token = db.Column(db.String(200), nullable=True)
    reset_token_expiry = db.Column(db.DateTime, nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class Detection(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    filename = db.Column(db.String(200), nullable=False)
    type = db.Column(db.String(20))
    label = db.Column(db.String(10))
    confidence = db.Column(db.Float)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'))
    user = db.relationship('User', backref='detections')

with app.app_context():
    db.create_all()
    print("Database created!")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = None

def load_model():
    global model
    try:
        print("Loading Transfer Learning Model...")
        model = DeepfakeDetector().to(device)
        if os.path.exists('models/best_model.pth'):
            model.load_state_dict(torch.load('models/best_model.pth', map_location=device))
            model.eval()
            print("Model loaded successfully!")
            return True
        else:
            print("Model file not found!")
            return False
    except Exception as e:
        print(f"Error loading model: {e}")
        return False

load_model()

transform = transforms.Compose([
    transforms.Resize((112, 112)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
])

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def extract_face_from_image(image):
    try:
        img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        if len(faces) > 0:
            x, y, w, h = faces[0]
            padding = 10
            x = max(0, x - padding)
            y = max(0, y - padding)
            w = min(img.shape[1] - x, w + 2*padding)
            h = min(img.shape[0] - y, h + 2*padding)
            face = img[y:y+h, x:x+w]
            if face.size > 0:
                face = cv2.resize(face, (112, 112))
                face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
                return Image.fromarray(face)
        return None
    except Exception as e:
        print(f"Face extraction error: {e}")
        return None

def predict_image(image):
    if model is None:
        return None, None, "Model not loaded!"
    face = extract_face_from_image(image)
    if face is None:
        return None, None, "No face detected!"
    try:
        img_tensor = transform(face).unsqueeze(0)
        img_tensor = img_tensor.repeat(1, 30, 1, 1, 1)
        with torch.no_grad():
            img_tensor = img_tensor.to(device)
            output = model(img_tensor)
            probs = torch.softmax(output, 1)
            _, pred = torch.max(output, 1)
        return pred.item(), probs[0].cpu().numpy(), "Success"
    except Exception as e:
        return None, None, f"Prediction error: {str(e)}"

def send_reset_email(email, token):
    reset_url = url_for('reset_password', token=token, _external=True)
    msg = Message(
        subject='Password Reset Request',
        sender=app.config['MAIL_USERNAME'],
        recipients=[email]
    )
    msg.body = f'''
Hello,

You requested to reset your password for the Deepfake Detection System.

Click the link below to reset your password:
{reset_url}

This link will expire in 1 hour.

If you did not request this, please ignore this email.

Thanks,
Deepfake Detection Team
    '''
    mail.send(msg)

@app.route('/')
def index():
    return redirect(url_for('home'))

@app.route('/home')
def home():
    return render_template('home.html')

@app.route('/detect')
def detect():
    if 'user_id' not in session:
        flash('Please login first!', 'error')
        return redirect(url_for('login'))
    return render_template('detect.html')

@app.route('/image')
def image():
    if 'user_id' not in session:
        flash('Please login first!', 'error')
        return redirect(url_for('login'))
    return render_template('image.html')

@app.route('/transfer_learning')
def transfer_learning():
    return render_template('transfer_learning.html')

@app.route('/api/predict', methods=['POST'])
def api_predict():
    if 'user_id' not in session:
        return jsonify({'error': 'Please login first'}), 401
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    try:
        image = Image.open(file)
        pred, probs, msg = predict_image(image)
        if pred is None:
            return jsonify({'error': msg}), 400
        label = "REAL" if pred == 0 else "FAKE"
        confidence = float(probs[pred] * 100)
        real_score = float(probs[0] * 100)
        fake_score = float(probs[1] * 100)
        
        detection = Detection(
            filename=file.filename[:100],
            type='image',
            label=label,
            confidence=confidence,
            user_id=session['user_id']
        )
        db.session.add(detection)
        db.session.commit()
        
        return jsonify({
            'label': label,
            'confidence': confidence,
            'real_score': real_score,
            'fake_score': fake_score,
            'model': 'ResNeXt50 + LSTM (Transfer Learning)',
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/admin')
def admin():
    if 'user_id' not in session:
        flash('Please login first!', 'error')
        return redirect(url_for('login'))
    
    total = Detection.query.count()
    real = Detection.query.filter_by(label='REAL').count()
    fake = Detection.query.filter_by(label='FAKE').count()
    
    history = db.session.query(Detection, User).join(User, Detection.user_id == User.id).order_by(Detection.timestamp.desc()).limit(50).all()
    
    stats = {'total': total, 'real': real, 'fake': fake}
    history_data = []
    for detection, user in history:
        history_data.append({
            'id': detection.id,
            'filename': detection.filename,
            'type': detection.type,
            'label': detection.label,
            'confidence': f"{detection.confidence:.2f}",
            'timestamp': detection.timestamp.strftime('%Y-%m-%d %H:%M'),
            'user': user.username
        })
    return render_template('admin.html', stats=stats, history=history_data)

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = hashlib.md5(request.form['password'].encode()).hexdigest()
        user = User.query.filter_by(username=username, password=password).first()
        if user:
            session['user_id'] = user.id
            session['username'] = user.username
            flash('Login successful!', 'success')
            return redirect(url_for('home'))
        else:
            return render_template('login.html', error='Invalid username or password!')
    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form['username']
        password = hashlib.md5(request.form['password'].encode()).hexdigest()
        email = request.form.get('email', '')
        
        if User.query.filter_by(username=username).first():
            return render_template('signup.html', error='Username already exists!')
        
        if email and User.query.filter_by(email=email).first():
            return render_template('signup.html', error='Email already registered!')
        
        user = User(username=username, password=password, email=email)
        db.session.add(user)
        db.session.commit()
        flash('Registration successful! Please login.', 'success')
        return redirect(url_for('login'))
    return render_template('signup.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('Logged out successfully!', 'success')
    return redirect(url_for('home'))

@app.route('/privacy')
def privacy():
    return render_template('privacy.html')

@app.route('/terms')
def terms():
    return render_template('terms.html')

@app.route('/delete/<int:id>')
def delete_detection(id):
    if 'user_id' not in session:
        flash('Please login first!', 'error')
        return redirect(url_for('login'))
    
    detection = Detection.query.get(id)
    if detection:
        db.session.delete(detection)
        db.session.commit()
        flash('Record deleted successfully!', 'success')
    else:
        flash('Record not found!', 'error')
    
    return redirect(url_for('admin'))

@app.route('/clear_all')
def clear_all():
    if 'user_id' not in session:
        flash('Please login first!', 'error')
        return redirect(url_for('login'))
    
    try:
        count = Detection.query.count()
        Detection.query.delete()
        db.session.commit()
        flash(f'All {count} records deleted successfully!', 'success')
    except Exception as e:
        db.session.rollback()
        flash(f'Error: {str(e)}', 'error')
    
    return redirect(url_for('admin'))

@app.route('/forgot_password', methods=['GET', 'POST'])
def forgot_password():
    if request.method == 'POST':
        email = request.form['email']
        user = User.query.filter_by(email=email).first()
        
        if user:
            token = secrets.token_urlsafe(32)
            user.reset_token = token
            user.reset_token_expiry = datetime.utcnow() + timedelta(hours=1)
            db.session.commit()
            
            try:
                send_reset_email(email, token)
                flash('Password reset link sent to your email!', 'success')
            except Exception as e:
                flash(f'Error sending email: {str(e)}', 'error')
        else:
            flash('No account found with this email!', 'error')
        
        return redirect(url_for('login'))
    
    return render_template('forgot_password.html')

@app.route('/reset_password/<token>', methods=['GET', 'POST'])
def reset_password(token):
    user = User.query.filter_by(reset_token=token).first()
    
    if not user:
        flash('Invalid or expired reset link!', 'error')
        return redirect(url_for('login'))
    
    if user.reset_token_expiry < datetime.utcnow():
        flash('Reset link has expired! Please request a new one.', 'error')
        return redirect(url_for('forgot_password'))
    
    if request.method == 'POST':
        new_password = request.form['password']
        confirm_password = request.form['confirm_password']
        
        if new_password != confirm_password:
            flash('Passwords do not match!', 'error')
            return render_template('reset_password.html', token=token)
        
        if len(new_password) < 6:
            flash('Password must be at least 6 characters!', 'error')
            return render_template('reset_password.html', token=token)
        
        user.password = hashlib.md5(new_password.encode()).hexdigest()
        user.reset_token = None
        user.reset_token_expiry = None
        db.session.commit()
        
        flash('Password reset successful! Please login with your new password.', 'success')
        return redirect(url_for('login'))
    
    return render_template('reset_password.html', token=token)

@app.route('/users')
def users():
    if 'user_id' not in session:
        flash('Please login first!', 'error')
        return redirect(url_for('login'))
    
    all_users = User.query.order_by(User.created_at.desc()).all()
    return render_template('users.html', users=all_users)

@app.route('/delete_user/<int:id>')
def delete_user(id):
    if 'user_id' not in session:
        flash('Please login first!', 'error')
        return redirect(url_for('login'))
    
    if id == 1:
        flash('Cannot delete the admin user!', 'error')
        return redirect(url_for('users'))
    
    user = User.query.get(id)
    if user:
        Detection.query.filter_by(user_id=id).delete()
        db.session.delete(user)
        db.session.commit()
        flash(f'User "{user.username}" deleted successfully!', 'success')
    else:
        flash('User not found!', 'error')
    
    return redirect(url_for('users'))

if __name__ == '__main__':
    print("\n" + "="*60)
    print("DEEPFAKE DETECTOR - TRANSFER LEARNING")
    print("="*60)
    print("Access your app:")
    print("   Home: http://127.0.0.1:5000/home")
    print("   Admin: http://127.0.0.1:5000/admin")
    print("="*60)
    app.run(debug=True, host='0.0.0.0', port=5000)