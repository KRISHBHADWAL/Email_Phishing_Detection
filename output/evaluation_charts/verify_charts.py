import json

with open(r'c:\Users\sonic\Email_phising-main\output\all_results.json', 'r') as f:
    results = json.load(f)

def check(label, match):
    return "OK" if match else "FAIL"

print('='*70)
print('CHART 1: Classical ML - Checking F1 and Train Time')
print('='*70)
chart1_data = {
    'Decision Tree':        (0.9449, 4.46),
    'CatBoost':             (0.9654, 61.29),
    'XGBoost':              (0.9681, 31.87),
    'Random Forest':        (0.9771, 3.56),
    'LightGBM':             (0.9773, 14.71),
    'Multinomial Naive Bayes': (0.9804, 1.79),
    'Logistic Regression':  (0.9824, 2.60),
    'Linear SVM':           (0.9838, 9.60),
    'SGD Classifier':       (0.9843, 1.88),
}
all_ok = True
for name, (chart_f1, chart_train) in chart1_data.items():
    actual = results[name]
    actual_f1 = round(actual['F1-Score (Macro)'], 4)
    actual_train = round(actual['Train Time (s)'], 2)
    f1_match = abs(chart_f1 - actual_f1) < 0.0001
    train_match = abs(chart_train - actual_train) < 0.01
    if not (f1_match and train_match):
        all_ok = False
    print(f'  {name:25s}  F1: {chart_f1:.4f} vs {actual_f1:.4f} [{check("f1", f1_match)}]  Train: {chart_train:.2f} vs {actual_train:.2f} [{check("t", train_match)}]')
print(f'  >> Chart 1: {"ALL CORRECT" if all_ok else "HAS ERRORS"}')
print()

print('='*70)
print('CHART 2: Transformers - Checking F1 and Latency')
print('='*70)
chart2_data = {
    'ELECTRA (Transformer)':    (0.9740, 1.51),
    'DistilBERT (Transformer)': (0.9770, 2.64),
    'DeBERTa (Transformer)':    (0.9815, 6.23),
    'XLNet (Transformer)':      (0.9815, 6.06),
    'ALBERT (Transformer)':     (0.9825, 5.94),
    'RoBERTa (Transformer)':    (0.9850, 4.43),
    'BERT (Transformer)':       (0.9880, 4.39),
}
all_ok = True
for name, (chart_f1, chart_lat) in chart2_data.items():
    actual = results[name]
    actual_f1 = round(actual['F1-Score (Macro)'], 4)
    actual_lat = round(actual['Inference Latency (ms/email)'], 2)
    f1_match = abs(chart_f1 - actual_f1) < 0.0001
    lat_match = abs(chart_lat - actual_lat) < 0.02
    if not (f1_match and lat_match):
        all_ok = False
    print(f'  {name:30s}  F1: {chart_f1:.4f} vs {actual_f1:.4f} [{check("f1", f1_match)}]  Lat: {chart_lat:.2f} vs {actual_lat:.2f} [{check("l", lat_match)}]')
print(f'  >> Chart 2: {"ALL CORRECT" if all_ok else "HAS ERRORS"}')
print()

print('='*70)
print('CHART 3: Adversarial - Checking Original F1 + Degradation')
print('='*70)
chart3 = {
    'SGD Classifier':       (0.9843, 0.6774, 31.17),
    'BiLSTM (DL)':          (0.9810, 0.9820, -0.10),
    'BERT (Transformer)':   (0.9880, 0.9710, 1.72),
}
all_ok = True
for name, (orig, adv, deg) in chart3.items():
    actual_f1 = round(results[name]['F1-Score (Macro)'], 4)
    f1_match = abs(orig - actual_f1) < 0.0001
    calc_deg = round((orig - adv) / orig * 100, 2)
    deg_match = abs(calc_deg - deg) < 0.1
    if not (f1_match and deg_match):
        all_ok = False
    print(f'  {name:25s}  OrigF1: {orig:.4f} vs {actual_f1:.4f} [{check("f1", f1_match)}]  Deg: {deg:.2f}% vs calc {calc_deg:.2f}% [{check("d", deg_match)}]')
print(f'  >> Chart 3: {"ALL CORRECT" if all_ok else "HAS ERRORS"}')
print()

print('='*70)
print('CHART 4: Grand Comparison - All 18 F1 scores')
print('='*70)
chart4_data = {
    'Decision Tree':        0.9449,
    'CatBoost':             0.9654,
    'XGBoost':              0.9681,
    'ELECTRA (Transformer)':0.9740,
    'Random Forest':        0.9771,
    'LightGBM':             0.9773,
    'DistilBERT (Transformer)':0.9770,
    'Multinomial Naive Bayes':0.9804,
    'BiLSTM (DL)':          0.9810,
    'DeBERTa (Transformer)':0.9815,
    'XLNet (Transformer)':  0.9815,
    'FNN (DL)':             0.9820,
    'Logistic Regression':  0.9824,
    'ALBERT (Transformer)': 0.9825,
    'Linear SVM':           0.9838,
    'SGD Classifier':       0.9843,
    'RoBERTa (Transformer)':0.9850,
    'BERT (Transformer)':   0.9880,
}
all_ok = True
for name, chart_f1 in chart4_data.items():
    actual_f1 = round(results[name]['F1-Score (Macro)'], 4)
    f1_match = abs(chart_f1 - actual_f1) < 0.0001
    if not f1_match:
        all_ok = False
    print(f'  {name:30s}  Chart={chart_f1:.4f} vs Actual={actual_f1:.4f} [{check("f1", f1_match)}]')
print(f'  >> Chart 4: {"ALL CORRECT" if all_ok else "HAS ERRORS"}')
print()

print('='*70)
print('CROSS-CHECK vs REPORT TABLES')
print('='*70)
# Table 2 from report
report_table2 = {
    'SGD Classifier': (0.9843, 0.9843, 1.88),
    'Linear SVM': (0.9838, 0.9838, 9.60),
    'Logistic Regression': (0.9824, 0.9824, 2.60),
    'Multinomial Naive Bayes': (0.9804, 0.9804, 1.79),
    'LightGBM': (0.9773, 0.9773, 14.71),
    'Random Forest': (0.9771, 0.9771, 3.56),
    'XGBoost': (0.9681, 0.9681, 31.87),
    'CatBoost': (0.9654, 0.9654, 61.29),
    'Decision Tree': (0.9449, 0.9449, 4.46),
}
print('Table 2 (Classical ML) vs JSON:')
for name, (acc, f1, train) in report_table2.items():
    actual = results[name]
    f1_ok = abs(f1 - round(actual['F1-Score (Macro)'], 4)) < 0.0001
    acc_ok = abs(acc - round(actual['Accuracy'], 4)) < 0.0001
    print(f'  {name:25s} F1={f1:.4f} [{check("", f1_ok)}]  Acc={acc:.4f} [{check("", acc_ok)}]')

# Table 3 from report
report_table3 = {
    'BERT (Transformer)': (0.9880, 0.9880, 4.39),
    'RoBERTa (Transformer)': (0.9850, 0.9850, 4.43),
    'ALBERT (Transformer)': (0.9825, 0.9825, 5.94),
    'XLNet (Transformer)': (0.9815, 0.9815, 6.06),
    'DeBERTa (Transformer)': (0.9815, 0.9815, 6.23),
    'DistilBERT (Transformer)': (0.9770, 0.9770, 2.64),
    'ELECTRA (Transformer)': (0.9740, 0.9740, 1.51),
}
print('\nTable 3 (Transformers) vs JSON:')
for name, (acc, f1, lat) in report_table3.items():
    actual = results[name]
    f1_ok = abs(f1 - round(actual['F1-Score (Macro)'], 4)) < 0.0001
    lat_ok = abs(lat - round(actual['Inference Latency (ms/email)'], 2)) < 0.02
    print(f'  {name:30s} F1={f1:.4f} [{check("", f1_ok)}]  Lat={lat:.2f}ms [{check("", lat_ok)}]')

print('\n>> VERIFICATION COMPLETE')
