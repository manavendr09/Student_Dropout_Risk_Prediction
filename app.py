import os
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import joblib
from flask import Flask, request, jsonify, send_from_directory
import re

app = Flask(__name__, static_folder='frontend')

# ── MODEL ARCHITECTURE (Must match training exactly) ──
class ResBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d,d), nn.LayerNorm(d), nn.GELU(),
                                 nn.Dropout(0.3), nn.Linear(d,d), nn.LayerNorm(d))
        self.act = nn.GELU()
    def forward(self, x): return self.act(x + self.net(x))

class Model(nn.Module):
    def __init__(self, n, k=3):
        super().__init__()
        self.bn   = nn.BatchNorm1d(n)
        self.stem = nn.Sequential(nn.Linear(n,256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.3))
        self.res  = nn.Sequential(ResBlock(256), ResBlock(256))
        self.head = nn.Sequential(nn.Linear(256,128), nn.GELU(), nn.Dropout(0.4),
                                  nn.Linear(128,64), nn.GELU(), nn.Linear(64,k))
    def forward(self, x): return self.head(self.res(self.stem(self.bn(x))))

# ── GLOBALS ──
DEVICE = torch.device('cpu')
model = None
scaler = None
att_means = None
features_list = None

def load_resources():
    global model, scaler, att_means, features_list
    print("Loading resources...")
    features_list = joblib.load('models/features_list.pkl')
    scaler = joblib.load('models/scaler.pkl')
    att_means = joblib.load('models/att_means.pkl')
    
    model = Model(len(features_list)).to(DEVICE)
    model.load_state_dict(torch.load('models/best_model.pth', map_location=DEVICE))
    model.eval()
    print("All resources loaded.")

# ── FEATURE ENGINEERING (Same as training) ──
def engineer_tabular(d):
    # Mapping dicts
    gender_map = {'M':0,'F':1,'Other':2}
    hostel_map = {'Day Scholar':0,'Hostel':1}
    income_map = {'Low':0,'Medium':1,'High':2}
    edu_map = {'High School':0,'Bachelors':1,'Masters':2,'PhD':3}
    branch_map = {'CSE':0,'IT':1,'AIML':2,'CSE-DS':3,'ECE':4,'ME':5,'CE':6}
    
    d['gender_enc']  = d['gender'].map(gender_map).fillna(0)
    d['hostel_enc']  = d['hostel_status'].map(hostel_map).fillna(0)
    d['income_enc']  = d['family_income'].map(income_map).fillna(1)
    d['edu_enc']     = d['parent_education'].map(edu_map).fillna(0)
    d['branch_enc']  = d['branch'].map(branch_map).fillna(0)
    
    d['commute_time_mins'] = d['commute_time_mins'].fillna(30.0) # Fallback median
    
    cgpa = ['cgpa_sem1','cgpa_sem2','cgpa_sem3','cgpa_sem4']
    bl   = ['backlogs_sem1','backlogs_sem2','backlogs_sem3']
    
    # Ensure columns exist, fill with 0 if missing
    for c in cgpa + bl:
        if c not in d: d[c] = 0.0
        
    d['cgpa_mean']  = d[cgpa].mean(1)
    d['cgpa_min']   = d[cgpa].min(1)
    d['cgpa_trend'] = d['cgpa_sem4'] - d['cgpa_sem1']
    d['cgpa_std']   = d[cgpa].std(1).fillna(0)
    
    d['total_bl']   = d[bl].sum(1)
    d['max_bl']     = d[bl].max(1)
    d['bl_growth']  = d['backlogs_sem3'] - d['backlogs_sem1']
    d['has_bl']     = (d['total_bl'] > 0).astype(int)
    
    d['low_cgpa_high_bl'] = ((d['cgpa_mean']<6.5) & (d['total_bl']>2)).astype(int)
    
    if 'screen_time_hours' not in d: d['screen_time_hours'] = 4.0
    if 'scholarship' not in d: d['scholarship'] = 0
    if 'part_time_job' not in d: d['part_time_job'] = 0
    
    d['risk_score'] = (-d['cgpa_mean']*0.5 + d['total_bl']*0.3
                      + d['screen_time_hours']*0.1 - d['scholarship']*0.2
                      + d['part_time_job']*0.15)
    return d

def nlp_feats(text):
    RISK_KW = {'dropout','financial','stress','demotivated','backlogs','struggling',
               'dropping','absent','fail','concern','warning','worried','missed','difficulty'}
    POS_KW  = {'well','good','excellent','improve','motivated','progress',
               'performing','engaged','success'}
    
    t = str(text).lower()
    words = re.findall(r'\b\w+\b', t)
    return {
        'nlp_risk':      sum(1 for w in words if w in RISK_KW),
        'nlp_pos':       sum(1 for w in words if w in POS_KW),
        'nlp_dropout':   int('dropout' in t),
        'nlp_financial': int('financial' in t),
        'nlp_stress':    int('stress' in t),
        'nlp_backlog':   int('backlog' in t),
        'nlp_sent':      (sum(1 for w in words if w in POS_KW) - sum(1 for w in words if w in RISK_KW)),
    }

# ── ROUTES ──
@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/<path:path>')
def static_proxy(path):
    return send_from_directory(app.static_folder, path)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        df = pd.DataFrame([data])
        
        # 1. Tabular features
        df = engineer_tabular(df)
        
        # 2. NLP features (if provided)
        note = df['counsellor_note'].iloc[0] if 'counsellor_note' in df else ""
        nlp_dict = nlp_feats(note)
        for k, v in nlp_dict.items():
            df[k] = v
            
        # 3. Attendance features (Fill with dataset means since we don't have past history for new inferences)
        for k, v in att_means.items():
            df[k] = v
            
        # Select correct features
        for f in features_list:
            if f not in df:
                df[f] = 0.0 # Safety fallback
                
        X_df = df[features_list]
        X = X_df.fillna(0).values.astype(np.float32)
        
        # Scale
        X_scaled = scaler.transform(X)
        
        # Predict
        with torch.no_grad():
            tensor_X = torch.tensor(X_scaled, dtype=torch.float32).to(DEVICE)
            logits = model(tensor_X)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            
        pred_idx = int(np.argmax(probs))
        class_map = {0: 'low', 1: 'medium', 2: 'high'}
        
        return jsonify({
            'status': 'success',
            'predicted': class_map[pred_idx],
            'probabilities': {
                'low': float(probs[0]),
                'medium': float(probs[1]),
                'high': float(probs[2])
            }
        })

    except Exception as e:
        print(f"Error during prediction: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'status': 'error', 'message': str(e)}), 500

# Initialize resources for Gunicorn
load_resources()

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=7890, debug=True)
