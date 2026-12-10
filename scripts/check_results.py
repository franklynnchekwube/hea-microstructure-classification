"""Check that committed evaluation artifacts are present and mutually consistent."""
from pathlib import Path
import csv
import json

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
FILES = [
    'all_models_validation_comparison.csv',
    'final_test_metrics.csv',
    'final_classification_report.csv',
    'final_test_predictions.csv',
    'selected_model.json',
    'figures/final_test_confusion_matrix.png',
    'figures/validation_model_comparison.png',
    'composition_only_training_history.csv',
    'composition_processing_training_history.csv',
]
for f in FILES:
    p = RESULTS / f
    assert p.is_file() and p.stat().st_size > 0, f'Missing/empty: {p}'

with (RESULTS / 'all_models_validation_comparison.csv').open(newline='') as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 6, f'Expected 6 validation configurations, found {len(rows)}'

selected = json.loads((RESULTS / 'selected_model.json').read_text())
ranked = sorted(rows, key=lambda r: (float(r['Macro F1']), float(r['Accuracy'])), reverse=True)
assert ranked[0]['Model ID'] == selected['model_id'], 'Selected model is not validation winner'

with (RESULTS / 'final_test_metrics.csv').open(newline='') as f:
    test_rows = list(csv.DictReader(f))
assert len(test_rows) == 1, 'Expected one final test model only'
assert test_rows[0]['Model'] == selected['model_id'], 'Test result model does not match selection'

with (RESULTS / 'final_test_predictions.csv').open(newline='') as f:
    preds = list(csv.DictReader(f))
assert len(preds) == 200, f'Expected 200 test records, found {len(preds)}'
correct = sum(p['Actual Label'] == p['Predicted Label'] for p in preds)
accuracy = correct / len(preds)
assert abs(accuracy - float(test_rows[0]['Accuracy'])) < 1e-10, 'Test accuracy disagrees with predictions'

print('Results validated.')
print(f'Validation configurations: {len(rows)}')
print(f'Selected model: {selected["model_id"]} (macro F1={float(selected["validation_macro_f1"]):.4f})')
print(f'Test: {correct}/{len(preds)} correct (accuracy={accuracy:.4f})')
print(f'Test macro F1: {float(test_rows[0]["Macro F1"]):.4f}')
