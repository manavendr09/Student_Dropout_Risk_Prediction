# =======================================================================
# RETINA AI: Predict Student Dropout Risk with Deep Learning
# Full Multimodal Kaggle Notebook
# Datasets: train.csv  |  test.csv  |  Attendance_series.csv  |  Counsellor_notes.csv
# Target  : dropout_risk  →  0=Low Risk  |  1=Medium Risk  |  2=High Risk
# =======================================================================

# ── Cell 1: Imports & Setup ──────────────────────────────────────────────
import os, re, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device : {DEVICE}")
print(f"PyTorch: {torch.__version__}")

# ── Dynamic file finder (works regardless of Kaggle folder slug) ─────────
def find_file(filename, search_root='/kaggle/input'):
    for root, dirs, files in os.walk(search_root):
        if filename in files:
            return os.path.join(root, filename)
    return None

TRAIN_PATH   = find_file('train.csv')
TEST_PATH    = find_file('test.csv')
ATTEND_PATH  = find_file('Attendance_series.csv')
COUNSEL_PATH = find_file('Counsellor_notes.csv')
SAMPLE_PATH  = find_file('sample_submission.csv')

for label, path in [('train.csv', TRAIN_PATH), ('test.csv', TEST_PATH),
                     ('Attendance_series.csv', ATTEND_PATH),
                     ('Counsellor_notes.csv', COUNSEL_PATH),
                     ('sample_submission.csv', SAMPLE_PATH)]:
    print(f"{'✅' if path else '❌ MISSING':<12} {label:<30} → {path}")

assert TRAIN_PATH,  "train.csv not found — add competition data via 'Add Data'"
assert TEST_PATH,   "test.csv not found"
assert ATTEND_PATH, "Attendance_series.csv not found"

# ── Cell 2: Load Raw Data ────────────────────────────────────────────────
print("\n" + "="*55)
print("Loading all datasets...")
print("="*55)

train_df   = pd.read_csv(TRAIN_PATH)
test_df    = pd.read_csv(TEST_PATH)
attend_df  = pd.read_csv(ATTEND_PATH)
counsel_df = pd.read_csv(COUNSEL_PATH)  if COUNSEL_PATH else None
sample_df  = pd.read_csv(SAMPLE_PATH)

print(f"train.csv          : {train_df.shape}")
print(f"test.csv           : {test_df.shape}")
print(f"Attendance_series  : {attend_df.shape}")
print(f"Counsellor_notes   : {counsel_df.shape if counsel_df is not None else 'NOT FOUND'}")
print(f"sample_submission  : {sample_df.shape}")

print("\nTarget distribution:")
print(train_df['dropout_risk'].value_counts().sort_index()
      .rename({0:'🟢 Low Risk', 1:'🟠 Medium Risk', 2:'🔴 High Risk'}))

# ── Cell 3: Tabular Feature Engineering ─────────────────────────────────
print("\n" + "="*55)
print("Engineering tabular features...")
print("="*55)

def engineer_tabular(df, is_train=True):
    d = df.copy()

    # ── Ordinal Encoding ──────────────────────────────────────
    d['gender_enc']         = d['gender'].map({'M': 0, 'F': 1, 'Other': 2}).fillna(0)
    d['hostel_enc']         = d['hostel_status'].map({'Day Scholar': 0, 'Hostel': 1}).fillna(0)
    d['income_enc']         = d['family_income'].map({'Low': 0, 'Medium': 1, 'High': 2}).fillna(1)
    d['edu_enc']            = d['parent_education'].map(
                                  {'High School': 0, 'Bachelors': 1, 'Masters': 2, 'PhD': 3}
                              ).fillna(0)   # NaN → High School (conservative)
    d['branch_enc']         = d['branch'].map(
                                  {'CSE': 0, 'IT': 1, 'AIML': 2, 'CSE-DS': 3,
                                   'ECE': 4, 'ME': 5, 'CE': 6}
                              ).fillna(0)

    # ── Missing value imputation ─────────────────────────────
    d['commute_time_mins']  = d['commute_time_mins'].fillna(d['commute_time_mins'].median())

    # ── CGPA-derived features ────────────────────────────────
    cgpa_cols = ['cgpa_sem1', 'cgpa_sem2', 'cgpa_sem3', 'cgpa_sem4']
    d['cgpa_mean']    = d[cgpa_cols].mean(axis=1)
    d['cgpa_min']     = d[cgpa_cols].min(axis=1)
    d['cgpa_max']     = d[cgpa_cols].max(axis=1)
    d['cgpa_std']     = d[cgpa_cols].std(axis=1).fillna(0)
    d['cgpa_trend']   = d['cgpa_sem4'] - d['cgpa_sem1']   # positive = improving
    d['cgpa_drop']    = (d['cgpa_sem2'] - d['cgpa_sem1']) + (d['cgpa_sem3'] - d['cgpa_sem2'])

    # ── Backlog-derived features ─────────────────────────────
    backlog_cols = ['backlogs_sem1', 'backlogs_sem2', 'backlogs_sem3']
    d['total_backlogs']   = d[backlog_cols].sum(axis=1)
    d['max_backlogs']     = d[backlog_cols].max(axis=1)
    d['backlog_growth']   = d['backlogs_sem3'] - d['backlogs_sem1']
    d['has_backlogs']     = (d['total_backlogs'] > 0).astype(int)

    # ── Interaction features ─────────────────────────────────
    d['low_cgpa_high_backlog'] = ((d['cgpa_mean'] < 6.5) & (d['total_backlogs'] > 2)).astype(int)
    d['scholar_no_job']        = ((d['scholarship'] == 1) & (d['part_time_job'] == 0)).astype(int)
    d['high_screen_low_cgpa']  = ((d['screen_time_hours'] > 6) & (d['cgpa_mean'] < 6)).astype(int)
    d['risk_score']            = (
        -d['cgpa_mean'] * 0.5
        + d['total_backlogs'] * 0.3
        + d['screen_time_hours'] * 0.1
        - d['scholarship'] * 0.2
        + d['part_time_job'] * 0.15
    )

    return d

train_df = engineer_tabular(train_df, is_train=True)
test_df  = engineer_tabular(test_df,  is_train=False)

# Final feature list (all numeric, excluding id + target)
EXCLUDE = {'student_id', 'dropout_risk', 'branch', 'gender',
           'hostel_status', 'family_income', 'parent_education'}
TAB_COLS = [c for c in train_df.columns
            if c not in EXCLUDE
            and train_df[c].dtype in [np.float64, np.int64, np.float32, np.int32, bool]]

print(f"Tabular features   : {len(TAB_COLS)}")
print(f"Columns            : {TAB_COLS}")

# ── Cell 4: Attendance Time-Series Features ──────────────────────────────
print("\n" + "="*55)
print("Processing Attendance_series.csv...")
print("="*55)
# Structure: student_id | semester(1-3) | week(1-8) | subject(Core_1/Core_2/Elective) | attendance_pct

# Per student×semester×subject mean attendance
att_subj = (attend_df
            .groupby(['student_id', 'semester', 'subject'])['attendance_pct']
            .mean()
            .reset_index())

att_pivot = att_subj.pivot_table(
    index='student_id', columns=['semester', 'subject'],
    values='attendance_pct'
).reset_index()
att_pivot.columns = (
    ['student_id'] +
    [f'att_sem{int(sem)}_{subj.lower().replace("_","")}' for sem, subj in att_pivot.columns[1:]]
)

# Overall attendance stats per student
att_stats = (attend_df
             .groupby('student_id')['attendance_pct']
             .agg(['mean','min','std'])
             .rename(columns={'mean':'att_mean','min':'att_min','std':'att_std'})
             .reset_index())

# Weekly trend: slope of attendance over weeks (positive = improving)
def attendance_trend(grp):
    x = grp['week'].values.astype(float)
    y = grp['attendance_pct'].values
    if len(x) > 1:
        return np.polyfit(x, y, 1)[0]
    return 0.0

att_trend = (attend_df
             .groupby('student_id')
             .apply(attendance_trend, include_groups=False)
             .reset_index()
             .rename(columns={0: 'att_trend'}))

# Low attendance flag (< 75% mean = at-risk threshold)
att_stats['att_low_flag'] = (att_stats['att_mean'] < 0.75).astype(int)
att_stats['att_std']      = att_stats['att_std'].fillna(0)

# Merge all attendance features
att_all = att_pivot.merge(att_stats, on='student_id', how='left')
att_all = att_all.merge(att_trend, on='student_id', how='left')
att_all = att_all.fillna(att_all.select_dtypes(include=np.number).mean())

ATT_COLS = [c for c in att_all.columns if c != 'student_id']
print(f"Attendance features: {len(ATT_COLS)}")
print(f"Columns            : {ATT_COLS}")

# Merge into train / test
train_df = train_df.merge(att_all, on='student_id', how='left')
test_df  = test_df.merge(att_all,  on='student_id', how='left')

# Fill any remaining NaN with column means from train
att_means = train_df[ATT_COLS].mean()
train_df[ATT_COLS] = train_df[ATT_COLS].fillna(att_means)
test_df[ATT_COLS]  = test_df[ATT_COLS].fillna(att_means)

# ── Cell 5: NLP Counsellor Notes Features ───────────────────────────────
print("\n" + "="*55)
print("Processing Counsellor_notes.csv (NLP)...")
print("="*55)

# Keyword sets derived from actual notes
RISK_KEYWORDS   = {'dropout', 'financial', 'stress', 'demotivated', 'backlogs',
                   'struggling', 'dropping', 'absent', 'fail', 'concern', 'problem',
                   'warning', 'worried', 'missed', 'issue', 'difficulty'}
POSITIVE_KEYWORDS = {'well', 'good', 'excellent', 'improve', 'motivated', 'progress',
                     'performing', 'engaged', 'success', 'attendance', 'resolved'}
ACTION_KEYWORDS   = {'action plan', 'follow-up', 'tutoring', 'discussed', 'advised',
                     'monitor', 'counselled', 'referred'}

def extract_nlp_features(text):
    text  = str(text).lower()
    words = re.findall(r'\b\w+\b', text)
    word_set = set(words)
    return {
        'nlp_char_len':      len(text),
        'nlp_word_count':    len(words),
        'nlp_risk_words':    sum(1 for w in words if w in RISK_KEYWORDS),
        'nlp_pos_words':     sum(1 for w in words if w in POSITIVE_KEYWORDS),
        'nlp_action_words':  sum(1 for w in text.split('. ') if any(k in w for k in ACTION_KEYWORDS)),
        'nlp_has_dropout':   int('dropout' in text or 'drop out' in text or 'dropping out' in text),
        'nlp_has_financial': int('financial' in text),
        'nlp_has_backlog':   int('backlog' in text),
        'nlp_has_stress':    int('stress' in text),
        'nlp_sentiment':     (sum(1 for w in words if w in POSITIVE_KEYWORDS) -
                              sum(1 for w in words if w in RISK_KEYWORDS)),
    }

if counsel_df is not None:
    nlp_feats = counsel_df['counsellor_note'].apply(extract_nlp_features)
    nlp_df    = pd.DataFrame(list(nlp_feats))
    nlp_df['student_id'] = counsel_df['student_id'].values

    NLP_COLS = [c for c in nlp_df.columns if c.startswith('nlp_')]
    print(f"NLP features       : {len(NLP_COLS)}")
    print(f"Columns            : {NLP_COLS}")

    train_df = train_df.merge(nlp_df, on='student_id', how='left')
    test_df  = test_df.merge(nlp_df,  on='student_id', how='left')

    nlp_means = train_df[NLP_COLS].mean()
    train_df[NLP_COLS] = train_df[NLP_COLS].fillna(nlp_means)
    test_df[NLP_COLS]  = test_df[NLP_COLS].fillna(nlp_means)
else:
    NLP_COLS = []
    print("Counsellor notes not available — NLP features skipped")

# ── Cell 6: Final Feature Matrix ─────────────────────────────────────────
print("\n" + "="*55)
print("Assembling final feature matrix...")
print("="*55)

ALL_FEATURES = TAB_COLS + ATT_COLS + NLP_COLS
ALL_FEATURES = [c for c in ALL_FEATURES if c in train_df.columns]
print(f"Total features     : {len(ALL_FEATURES)}")

X = train_df[ALL_FEATURES].fillna(0).values.astype(np.float32)
y = train_df['dropout_risk'].values.astype(np.int64)

X_test_raw = test_df[ALL_FEATURES].fillna(0).values.astype(np.float32)
test_ids   = test_df['student_id'].values

# Stratified 80/20 split
X_tr, X_val, y_tr, y_val = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)

scaler = StandardScaler()
X_tr   = scaler.fit_transform(X_tr)
X_val  = scaler.transform(X_val)
X_test = scaler.transform(X_test_raw)

print(f"Train : {X_tr.shape}  |  Val : {X_val.shape}  |  Test : {X_test.shape}")
print(f"\nTrain class distribution:")
unique, counts = np.unique(y_tr, return_counts=True)
for cls, cnt in zip(unique, counts):
    name = {0:'🟢 Low', 1:'🟠 Medium', 2:'🔴 High'}[cls]
    print(f"  {name}: {cnt} ({cnt/len(y_tr)*100:.1f}%)")

# ── Cell 7: PyTorch Dataset ──────────────────────────────────────────────
class DropoutDataset(Dataset):
    def __init__(self, X, y=None):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y if y is not None else np.zeros(len(X), dtype=np.int64),
                              dtype=torch.long)
    def __len__(self):  return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i]

BATCH = 128
train_loader = DataLoader(DropoutDataset(X_tr,  y_tr),  batch_size=BATCH, shuffle=True,  num_workers=0, pin_memory=True)
val_loader   = DataLoader(DropoutDataset(X_val, y_val), batch_size=BATCH, shuffle=False, num_workers=0)
test_loader  = DataLoader(DropoutDataset(X_test),       batch_size=BATCH, shuffle=False, num_workers=0)
print(f"Batches — Train:{len(train_loader)}  Val:{len(val_loader)}  Test:{len(test_loader)}")

# ── Cell 8: Model Architecture ───────────────────────────────────────────
class ResBlock(nn.Module):
    def __init__(self, dim, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim), nn.LayerNorm(dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim, dim), nn.LayerNorm(dim),
        )
        self.act = nn.GELU()
    def forward(self, x): return self.act(x + self.net(x))

class DropoutRiskModel(nn.Module):
    """
    Deep Residual MLP for 3-class dropout risk prediction.
    Inputs: fused tabular + attendance + NLP features (all scalar after preprocessing).
    Architecture:
        Input(N) → Linear(256) → GELU → ResBlock(256)×2 → Linear(128)
                 → GELU → Dropout(0.4) → Linear(3) → Softmax
    """
    def __init__(self, input_dim, num_classes=3):
        super().__init__()
        self.input_bn = nn.BatchNorm1d(input_dim)
        self.stem = nn.Sequential(
            nn.Linear(input_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.3),
        )
        self.res_blocks = nn.Sequential(
            ResBlock(256, dropout=0.3),
            ResBlock(256, dropout=0.3),
        )
        self.head = nn.Sequential(
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(0.4),
            nn.Linear(128, 64),  nn.GELU(),
            nn.Linear(64, num_classes),
        )
    def forward(self, x):
        x = self.input_bn(x)
        x = self.stem(x)
        x = self.res_blocks(x)
        return self.head(x)

model  = DropoutRiskModel(len(ALL_FEATURES), num_classes=3).to(DEVICE)
params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\nModel: {model.__class__.__name__}")
print(f"Input features : {len(ALL_FEATURES)}")
print(f"Parameters     : {params:,}")

# ── Cell 9: Training Setup ───────────────────────────────────────────────
# Class-weighted loss (balanced sqrt weighting)
class_counts  = np.bincount(y_tr, minlength=3)
weights_np    = np.sqrt(len(y_tr) / (3 * np.maximum(class_counts, 1)))
weights_np   /= weights_np.sum()
class_weights = torch.tensor(weights_np, dtype=torch.float32).to(DEVICE)
print(f"Class counts  : Low={class_counts[0]}  Medium={class_counts[1]}  High={class_counts[2]}")
print(f"Class weights : {weights_np.round(4)}")

criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
optimizer = optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=40, eta_min=1e-5)

EPOCHS       = 40
PATIENCE     = 8
best_f1      = 0.0
patience_ctr = 0
history      = {'train_loss':[], 'val_loss':[], 'train_acc':[], 'val_acc':[], 'val_f1':[]}
os.makedirs('/kaggle/working/checkpoints', exist_ok=True)

# ── Cell 10: Training Loop ───────────────────────────────────────────────
for epoch in range(1, EPOCHS + 1):
    # Train
    model.train()
    t_loss, t_preds, t_tgts = 0.0, [], []
    for xb, yb in train_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        logits = model(xb)
        loss   = criterion(logits, yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        t_loss  += loss.item() * yb.size(0)
        t_preds += torch.argmax(logits, 1).cpu().tolist()
        t_tgts  += yb.cpu().tolist()

    t_loss /= len(train_loader.dataset)
    t_acc   = accuracy_score(t_tgts, t_preds)

    # Validate
    model.eval()
    v_loss, v_preds, v_tgts = 0.0, [], []
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            logits  = model(xb)
            v_loss += criterion(logits, yb).item() * yb.size(0)
            v_preds+= torch.argmax(logits, 1).cpu().tolist()
            v_tgts += yb.cpu().tolist()

    v_loss /= len(val_loader.dataset)
    v_acc   = accuracy_score(v_tgts, v_preds)
    v_f1    = f1_score(v_tgts, v_preds, average='macro', zero_division=0)

    scheduler.step()
    history['train_loss'].append(t_loss)
    history['val_loss'].append(v_loss)
    history['train_acc'].append(t_acc)
    history['val_acc'].append(v_acc)
    history['val_f1'].append(v_f1)

    mark = ''
    if v_f1 > best_f1:
        best_f1 = v_f1
        patience_ctr = 0
        torch.save(model.state_dict(), '/kaggle/working/checkpoints/best_model.pth')
        mark = '  ✅ saved'
    else:
        patience_ctr += 1
        if patience_ctr >= PATIENCE:
            print(f"\n⏹  Early stopping at epoch {epoch} | best val F1 = {best_f1:.4f}")
            break

    print(f"Ep {epoch:02d}/{EPOCHS} | TLoss={t_loss:.4f} TAcc={t_acc:.4f} | "
          f"VLoss={v_loss:.4f} VAcc={v_acc:.4f} VF1={v_f1:.4f}{mark}")

print(f"\nBest Validation Macro F1: {best_f1:.4f}")

# ── Cell 11: Evaluate Best Model ────────────────────────────────────────
model.load_state_dict(torch.load('/kaggle/working/checkpoints/best_model.pth'))
model.eval()

final_preds, final_tgts = [], []
with torch.no_grad():
    for xb, yb in val_loader:
        xb = xb.to(DEVICE)
        final_preds += torch.argmax(model(xb), 1).cpu().tolist()
        final_tgts  += yb.tolist()

print("\n" + "="*55)
print("FINAL VALIDATION RESULTS")
print("="*55)
print(f"Accuracy  : {accuracy_score(final_tgts, final_preds)*100:.2f}%")
print(f"Macro F1  : {f1_score(final_tgts, final_preds, average='macro', zero_division=0):.4f}")
print(f"\nClassification Report:")
print(classification_report(final_tgts, final_preds,
      target_names=['Low Risk', 'Medium Risk', 'High Risk'], zero_division=0))

# ── Cell 12: Training Curves ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.patch.set_facecolor('#050c1a')
for ax in axes:
    ax.set_facecolor('#0a1628')
    ax.tick_params(colors='#8da4c0')
    for sp in ax.spines.values(): sp.set_edgecolor('#1a2e4a')

ep = range(1, len(history['train_loss']) + 1)
axes[0].plot(ep, history['train_loss'], '#00d2c8', label='Train', linewidth=2)
axes[0].plot(ep, history['val_loss'],   '#f59e0b', label='Val',   linewidth=2)
axes[0].set_title('Loss', color='#e8f0fe', fontsize=13)
axes[0].legend(facecolor='#0d1e35', labelcolor='white')

axes[1].plot(ep, history['train_acc'], '#00d2c8', label='Train', linewidth=2)
axes[1].plot(ep, history['val_acc'],   '#f59e0b', label='Val',   linewidth=2)
axes[1].set_title('Accuracy', color='#e8f0fe', fontsize=13)
axes[1].legend(facecolor='#0d1e35', labelcolor='white')

axes[2].plot(ep, history['val_f1'], '#22c55e', linewidth=2)
axes[2].axhline(best_f1, color='#ef4444', linestyle='--', alpha=0.6, label=f'Best F1={best_f1:.4f}')
axes[2].set_title('Val Macro F1', color='#e8f0fe', fontsize=13)
axes[2].legend(facecolor='#0d1e35', labelcolor='white')

plt.tight_layout()
plt.savefig('/kaggle/working/training_curves.png', dpi=150, bbox_inches='tight',
            facecolor=fig.get_facecolor())
plt.show()
print("Saved: training_curves.png")

# ── Cell 13: Confusion Matrix ─────────────────────────────────────────────
LABELS = ['Low Risk', 'Medium Risk', 'High Risk']
cm = confusion_matrix(final_tgts, final_preds, labels=[0, 1, 2])

fig, ax = plt.subplots(figsize=(8, 6))
fig.patch.set_facecolor('#050c1a')
ax.set_facecolor('#0a1628')
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=LABELS, yticklabels=LABELS, ax=ax,
            linewidths=0.5, linecolor='#1a2e4a', annot_kws={'size': 14})
ax.set_xlabel('Predicted', color='#8da4c0', fontsize=12)
ax.set_ylabel('True',      color='#8da4c0', fontsize=12)
ax.set_title('Confusion Matrix — Validation Set', color='#e8f0fe', pad=15, fontsize=13)
plt.xticks(color='#8da4c0', rotation=25, ha='right')
plt.yticks(color='#8da4c0', rotation=0)
plt.tight_layout()
plt.savefig('/kaggle/working/confusion_matrix.png', dpi=150, bbox_inches='tight',
            facecolor=fig.get_facecolor())
plt.show()
print("Saved: confusion_matrix.png")

# ── Cell 14: Generate submission.csv ─────────────────────────────────────
print("\n" + "="*55)
print("Generating predictions on test.csv...")
print("="*55)

RISK_MAP = {0: 'Low Risk', 1: 'Medium Risk', 2: 'High Risk'}

model.eval()
test_preds = []
with torch.no_grad():
    for xb, _ in test_loader:
        xb = xb.to(DEVICE)
        test_preds += torch.argmax(model(xb), 1).cpu().tolist()

# Align to sample_submission order exactly
submission = sample_df[['student_id']].copy()
pred_map   = dict(zip(test_ids, test_preds))
submission['dropout_risk'] = submission['student_id'].map(pred_map)

# Fill any unmatched IDs with most common prediction
submission['dropout_risk'] = submission['dropout_risk'].fillna(
    pd.Series(test_preds).mode()[0]
).astype(int)

submission.to_csv('/kaggle/working/submission.csv', index=False)
print(f"\n✅ submission.csv saved!")
print(f"   Rows : {len(submission)}")
print(f"   Cols : {submission.columns.tolist()}")
print(f"\nPrediction breakdown:")
print(submission['dropout_risk'].value_counts().sort_index()
      .rename({0:'🟢 Low Risk', 1:'🟠 Medium Risk', 2:'🔴 High Risk'}))
print(f"\nFirst 5 rows:")
print(submission.head())
