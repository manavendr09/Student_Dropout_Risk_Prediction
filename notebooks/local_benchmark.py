import os, re, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report

SEED = 42; torch.manual_seed(SEED); np.random.seed(SEED)
DEVICE = torch.device('cpu')

BASE = r'c:\Users\manav\OneDrive\Documents\Desktop\retina_AI\data\raw'
train_df   = pd.read_csv(f'{BASE}/train.csv')
test_df    = pd.read_csv(f'{BASE}/test.csv')
attend_df  = pd.read_csv(f'{BASE}/Attendance_series.csv')
counsel_df = pd.read_csv(f'{BASE}/Counsellor_notes.csv')
print('Data loaded.')
print(f'Train: {train_df.shape} | Target: {train_df.dropout_risk.value_counts().to_dict()}')

# Tabular engineering
def engineer_tabular(df):
    d = df.copy()
    d['gender_enc']  = d['gender'].map({'M':0,'F':1,'Other':2}).fillna(0)
    d['hostel_enc']  = d['hostel_status'].map({'Day Scholar':0,'Hostel':1}).fillna(0)
    d['income_enc']  = d['family_income'].map({'Low':0,'Medium':1,'High':2}).fillna(1)
    d['edu_enc']     = d['parent_education'].map({'High School':0,'Bachelors':1,'Masters':2,'PhD':3}).fillna(0)
    d['branch_enc']  = d['branch'].map({'CSE':0,'IT':1,'AIML':2,'CSE-DS':3,'ECE':4,'ME':5,'CE':6}).fillna(0)
    d['commute_time_mins'] = d['commute_time_mins'].fillna(d['commute_time_mins'].median())
    cgpa = ['cgpa_sem1','cgpa_sem2','cgpa_sem3','cgpa_sem4']
    bl   = ['backlogs_sem1','backlogs_sem2','backlogs_sem3']
    d['cgpa_mean']  = d[cgpa].mean(1)
    d['cgpa_min']   = d[cgpa].min(1)
    d['cgpa_trend'] = d['cgpa_sem4'] - d['cgpa_sem1']
    d['cgpa_std']   = d[cgpa].std(1).fillna(0)
    d['total_bl']   = d[bl].sum(1)
    d['max_bl']     = d[bl].max(1)
    d['bl_growth']  = d['backlogs_sem3'] - d['backlogs_sem1']
    d['has_bl']     = (d['total_bl'] > 0).astype(int)
    d['low_cgpa_high_bl'] = ((d['cgpa_mean']<6.5) & (d['total_bl']>2)).astype(int)
    d['risk_score'] = (-d['cgpa_mean']*0.5 + d['total_bl']*0.3
                      + d['screen_time_hours']*0.1 - d['scholarship']*0.2
                      + d['part_time_job']*0.15)
    return d

train_df = engineer_tabular(train_df)
test_df  = engineer_tabular(test_df)

EXCLUDE  = {'student_id','dropout_risk','branch','gender','hostel_status','family_income','parent_education'}
TAB_COLS = [c for c in train_df.columns
            if c not in EXCLUDE and train_df[c].dtype in [np.float64,np.int64,np.float32,np.int32]]
print(f'Tabular features: {len(TAB_COLS)}')

# Attendance features
print('Building attendance features...')
att_subj  = attend_df.groupby(['student_id','semester','subject'])['attendance_pct'].mean().reset_index()
att_pivot = att_subj.pivot_table(index='student_id', columns=['semester','subject'], values='attendance_pct').reset_index()
new_cols  = ['student_id'] + [f'att_s{int(s)}_{sub.lower().replace("_","")}'
                               for s, sub in att_pivot.columns[1:]]
att_pivot.columns = new_cols

att_stats = (attend_df.groupby('student_id')['attendance_pct']
             .agg(['mean','min','std'])
             .rename(columns={'mean':'att_mean','min':'att_min','std':'att_std'})
             .reset_index())
att_stats['att_low']  = (att_stats['att_mean'] < 0.75).astype(int)
att_stats['att_std']  = att_stats['att_std'].fillna(0)

att_all  = att_pivot.merge(att_stats, on='student_id', how='left').fillna(0)
ATT_COLS = [c for c in att_all.columns if c != 'student_id']
print(f'Attendance features: {len(ATT_COLS)}')

train_df = train_df.merge(att_all, on='student_id', how='left')
test_df  = test_df.merge(att_all,  on='student_id', how='left')
att_means = train_df[ATT_COLS].mean()
train_df[ATT_COLS] = train_df[ATT_COLS].fillna(att_means)
test_df[ATT_COLS]  = test_df[ATT_COLS].fillna(att_means)

# NLP features
RISK_KW = {'dropout','financial','stress','demotivated','backlogs','struggling',
           'dropping','absent','fail','concern','warning','worried','missed','difficulty'}
POS_KW  = {'well','good','excellent','improve','motivated','progress',
           'performing','engaged','success'}

def nlp_feats(text):
    t = str(text).lower()
    words = re.findall(r'\b\w+\b', t)
    return {
        'nlp_risk':      sum(1 for w in words if w in RISK_KW),
        'nlp_pos':       sum(1 for w in words if w in POS_KW),
        'nlp_dropout':   int('dropout' in t),
        'nlp_financial': int('financial' in t),
        'nlp_stress':    int('stress' in t),
        'nlp_backlog':   int('backlog' in t),
        'nlp_sent':      (sum(1 for w in words if w in POS_KW)
                         - sum(1 for w in words if w in RISK_KW)),
    }

nlp_df   = pd.DataFrame(list(counsel_df['counsellor_note'].apply(nlp_feats)))
nlp_df['student_id'] = counsel_df['student_id'].values
NLP_COLS = [c for c in nlp_df.columns if c.startswith('nlp_')]
print(f'NLP features: {len(NLP_COLS)}')

train_df = train_df.merge(nlp_df, on='student_id', how='left')
test_df  = test_df.merge(nlp_df,  on='student_id', how='left')
train_df[NLP_COLS] = train_df[NLP_COLS].fillna(0)
test_df[NLP_COLS]  = test_df[NLP_COLS].fillna(0)

# Final feature matrix
ALL_FEAT = [c for c in TAB_COLS + ATT_COLS + NLP_COLS if c in train_df.columns]
print(f'Total features: {len(ALL_FEAT)}')

X = train_df[ALL_FEAT].fillna(0).values.astype(np.float32)
y = train_df['dropout_risk'].values.astype(np.int64)

X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
sc = StandardScaler()
X_tr  = sc.fit_transform(X_tr)
X_val = sc.transform(X_val)

class DS(Dataset):
    def __init__(self, X, y=None):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y if y is not None else np.zeros(len(X), dtype=np.int64), dtype=torch.long)
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i]

tr_ld = DataLoader(DS(X_tr, y_tr),  batch_size=128, shuffle=True)
v_ld  = DataLoader(DS(X_val, y_val), batch_size=128, shuffle=False)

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

model = Model(len(ALL_FEAT)).to(DEVICE)
cc  = np.bincount(y_tr, minlength=3)
wt  = np.sqrt(len(y_tr) / (3 * np.maximum(cc, 1)));  wt /= wt.sum()
print(f'Class counts: {cc}   Weights: {wt.round(4)}')

crit = nn.CrossEntropyLoss(weight=torch.tensor(wt, dtype=torch.float32), label_smoothing=0.1)
opt  = optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
sch  = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30, eta_min=1e-5)

best_f1, best_state = 0.0, None
for ep in range(1, 31):
    model.train()
    for xb, yb in tr_ld:
        opt.zero_grad()
        loss = crit(model(xb), yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    sch.step()

    model.eval()
    preds = []
    with torch.no_grad():
        for xb, _ in v_ld:
            preds += torch.argmax(model(xb), 1).tolist()
    vf1  = f1_score(y_val, preds, average='macro', zero_division=0)
    vacc = accuracy_score(y_val, preds)
    if vf1 > best_f1:
        best_f1    = vf1
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    if ep % 5 == 0 or ep == 1:
        print(f'Ep {ep:02d}/30 | Acc={vacc*100:.2f}%  F1={vf1:.4f}  [best={best_f1:.4f}]')

model.load_state_dict(best_state)
model.eval()
preds = []
with torch.no_grad():
    for xb, _ in v_ld:
        preds += torch.argmax(model(xb), 1).tolist()

print()
print('=' * 55)
print(f'FINAL Validation Accuracy : {accuracy_score(y_val, preds)*100:.2f}%')
print(f'FINAL Macro F1-Score      : {f1_score(y_val, preds, average="macro", zero_division=0):.4f}')
print('=' * 55)
print()
print(classification_report(y_val, preds,
      target_names=['Low Risk', 'Medium Risk', 'High Risk'], zero_division=0))
