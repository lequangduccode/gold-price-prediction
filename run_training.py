import sys, os
sys.path.insert(0, 'd:/final ttnt')
os.chdir('d:/final ttnt')
from src.utils import load_processed_data
from src.models import train_all_models

df = load_processed_data('gold_features.csv')
print('Training all models...')
out = train_all_models(df)

print()
print('=== FINAL RESULTS ===')
for k, v in out['results'].items():
    name = v['model_name']
    acc  = v['accuracy']
    f1   = v['f1_score']
    t    = v['train_time']
    print(f'  {name:<35} Acc={acc:.4f}  F1={f1:.4f}  Time={t:.1f}s')
