import os
import argparse
import yaml
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score
)
import models
import extract_feats.opensmile as of
import extract_feats.librosa as lf

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class Config:
    def __init__(self, entries: dict = {}):
        for k, v in entries.items():
            if k != 'params' and isinstance(v, dict):
                self.__dict__[k] = Config(v)
            else:
                self.__dict__[k] = v


def load_config(file_path: str) -> dict:
    with open(file_path, 'r', encoding='utf-8') as f:
        config = yaml.load(f.read(), Loader=yaml.FullLoader)
    return config


def parse_opt():
    parser = argparse.ArgumentParser(description='Test model accuracy')
    parser.add_argument(
        '--config',
        type=str,
        default='configs/lstm.yaml',
        help='path to the configuration file (yaml)'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='test_results',
        help='directory to save test results'
    )
    args = parser.parse_args()
    config_dict = load_config(args.config)
    config = Config(config_dict)
    return config, args.output_dir


def load_test_data(config):
    if config.feature_method == 'o':
        x_train, x_test, y_train, y_test = of.load_feature(config, train=True)
    elif config.feature_method == 'l':
        x_train, x_test, y_train, y_test = lf.load_feature(config, train=True)
    return x_train, x_test, y_train, y_test


def plot_confusion_matrix(cm, class_labels, output_path):
    fig, ax = plt.subplots(figsize=(10, 8))

    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    im = ax.imshow(cm_normalized, interpolation='nearest', cmap=plt.cm.Blues, vmin=0, vmax=1)
    ax.figure.colorbar(im, ax=ax)

    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=class_labels,
           yticklabels=class_labels,
           title='Confusion Matrix',
           ylabel='True Label',
           xlabel='Predicted Label')

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            value = cm_normalized[i, j]
            ax.text(j, i, f'{value:.2f}',
                    ha="center", va="center",
                    color="white" if value > thresh else "black",
                    fontsize=12)

    fig.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f'Confusion matrix saved to: {output_path}')


def test_model_accuracy(config, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    print('=' * 60)
    print('Model Accuracy Test')
    print('=' * 60)
    print(f'Model: {config.model}')
    print(f'Checkpoint: {config.checkpoint_name}')
    print(f'Feature method: {config.feature_method}')
    print('=' * 60)

    print('\n[1/4] Loading test data...')
    x_train, x_test, y_train, y_test = load_test_data(config)
    print(f'  Training samples: {len(x_train)}')
    print(f'  Test samples: {len(x_test)}')
    print(f'  Feature dimension: {x_test.shape[1]}')

    print('\n[2/4] Loading model...')
    model = models.load(config)
    print('  Model loaded successfully.')

    print('\n[3/4] Making predictions...')
    y_pred = model.predict(x_test)

    print('\n[4/4] Evaluating model...')

    accuracy = accuracy_score(y_test, y_pred)
    precision_macro = precision_score(y_test, y_pred, average='macro', zero_division=0)
    recall_macro = recall_score(y_test, y_pred, average='macro', zero_division=0)
    f1_macro = f1_score(y_test, y_pred, average='macro', zero_division=0)
    precision_weighted = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall_weighted = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1_weighted = f1_score(y_test, y_pred, average='weighted', zero_division=0)

    print('\n' + '=' * 60)
    print('OVERALL METRICS')
    print('=' * 60)
    print(f'Accuracy:           {accuracy:.4f} ({accuracy * 100:.2f}%)')
    print(f'Precision (Macro):  {precision_macro:.4f}')
    print(f'Recall (Macro):     {recall_macro:.4f}')
    print(f'F1-Score (Macro):   {f1_macro:.4f}')

    cm = confusion_matrix(y_test, y_pred)

    print('\n' + '=' * 60)
    print('CONFUSION MATRIX')
    print('=' * 60)
    print(cm)

    report = classification_report(y_test, y_pred, target_names=config.class_labels, zero_division=0)

    print('\n' + '=' * 60)
    print('CLASSIFICATION REPORT')
    print('=' * 60)
    print(report)

    cm_path = os.path.join(output_dir, f'{config.checkpoint_name}_confusion_matrix.png')
    plot_confusion_matrix(cm, config.class_labels, cm_path)

    results_file = os.path.join(output_dir, f'{config.checkpoint_name}_results.txt')
    with open(results_file, 'w', encoding='utf-8') as f:
        f.write('=' * 60 + '\n')
        f.write('Model Accuracy Test Results\n')
        f.write('=' * 60 + '\n\n')
        f.write(f'Model: {config.model}\n')
        f.write(f'Checkpoint: {config.checkpoint_name}\n')
        f.write(f'Feature method: {config.feature_method}\n')
        f.write(f'Test samples: {len(x_test)}\n\n')
        f.write('=' * 60 + '\n')
        f.write('OVERALL METRICS\n')
        f.write('=' * 60 + '\n')
        f.write(f'Accuracy:           {accuracy:.4f} ({accuracy * 100:.2f}%)\n')
        f.write(f'Precision (Macro):  {precision_macro:.4f}\n')
        f.write(f'Recall (Macro):     {recall_macro:.4f}\n')
        f.write(f'F1-Score (Macro):   {f1_macro:.4f}\n')
        f.write(f'Precision (Weighted): {precision_weighted:.4f}\n')
        f.write(f'Recall (Weighted):    {recall_weighted:.4f}\n')
        f.write(f'F1-Score (Weighted):  {f1_weighted:.4f}\n\n')
        f.write('=' * 60 + '\n')
        f.write('CONFUSION MATRIX\n')
        f.write('=' * 60 + '\n')
        f.write(str(cm) + '\n\n')
        f.write('=' * 60 + '\n')
        f.write('CLASSIFICATION REPORT\n')
        f.write('=' * 60 + '\n')
        f.write(report)

    print(f'\nResults saved to: {results_file}')
    print('\n' + '=' * 60)
    print('Test completed!')
    print('=' * 60)

    return {
        'accuracy': accuracy,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'f1_macro': f1_macro,
        'confusion_matrix': cm,
        'classification_report': report
    }


if __name__ == '__main__':
    config, output_dir = parse_opt()
    test_model_accuracy(config, output_dir)
