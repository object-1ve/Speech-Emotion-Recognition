import yaml
import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

def plot_model_parameters(config_path):
    """
    读取配置文件并绘制模型参数图表

    Args:
        config_path (str): 配置文件路径
    """
    # 读取配置文件
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.load(f.read(), Loader=yaml.FullLoader)

    print(f"正在处理配置文件: {config_path}")
    print(f"模型类型: {config.get('model', 'unknown')}")

    # 提取参数
    model_params = {
        'rnn_size': config.get('rnn_size', 0),
        'hidden_size': config.get('hidden_size', 0),
        'dropout': config.get('dropout', 0),
    }

    training_params = {
        'epochs': config.get('epochs', 0),
        'batch_size': config.get('batch_size', 0),
        'learning_rate': config.get('lr', 0),
    }

    class_labels = config.get('class_labels', [])
    num_classes = len(class_labels)

    print(f"类别数量: {num_classes}")
    print(f"类别标签: {', '.join(class_labels)}")

    # 创建图表
    fig, axs = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('LSTM模型参数可视化', fontsize=16)

    # 1. 模型结构参数 - 条形图
    axs[0, 0].bar(model_params.keys(), list(model_params.values()))
    axs[0, 0].set_title('模型结构参数')
    axs[0, 0].set_ylabel('值')

    # 添加数值标签
    for i, (key, value) in enumerate(model_params.items()):
        axs[0, 0].text(i, value + 0.02, str(value), ha='center')

    # 2. 训练参数 - 条形图
    axs[0, 1].bar(training_params.keys(), list(training_params.values()))
    axs[0, 1].set_title('训练参数')
    axs[0, 1].set_ylabel('值')

    # 添加数值标签
    for i, (key, value) in enumerate(training_params.items()):
        axs[0, 1].text(i, value + 0.02, str(value), ha='center')

    # 3. 类别分布 - 饼图
    if num_classes > 0:
        axs[1, 0].pie([1]*num_classes, labels=class_labels, autopct='%1.1f%%')
        axs[1, 0].set_title('类别分布')
    else:
        axs[1, 0].text(0.5, 0.5, '无类别数据', ha='center', va='center')
        axs[1, 0].set_title('类别分布')

    # 4. 参数详情 - 文本框
    details = f"模型类型: {config.get('model', 'unknown')}\n"
    details += f"特征提取方法: {'librosa' if config.get('feature_method') == 'l' else 'opensmile'}\n"
    details += f"数据集路径: {config.get('data_path', 'unknown')}\n"
    details += f"特征存储路径: {config.get('feature_folder', 'unknown')}\n"
    details += f"模型保存路径: {config.get('checkpoint_path', 'unknown')}\n"
    details += f"模型名称: {config.get('checkpoint_name', 'unknown')}\n"

    axs[1, 1].axis('off')
    axs[1, 1].text(0.05, 0.95, details, fontsize=10, verticalalignment='top', bbox=dict(boxstyle='round', alpha=0.1))
    axs[1, 1].set_title('模型详情')

    # 调整布局
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    # 保存图表
    output_path = config_path.replace('.yaml', '_params.png')
    plt.savefig(output_path, dpi=150)
    print(f"模型参数图表已保存至: {output_path}")

    # 显示图表
    plt.show()

if __name__ == "__main__":
    config_path = "configs/lstm.yaml"
    print("正在生成模型参数图表...")
    plot_model_parameters(config_path)
