import yaml
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

def generate_lstm_architecture(config_path):
    """
    根据配置文件生成LSTM模型架构图

    Args:
        config_path (str): 配置文件路径
    """
    # 读取配置文件
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.load(f.read(), Loader=yaml.FullLoader)

    print(f"正在处理配置文件: {config_path}")
    print(f"模型类型: {config.get('model', 'unknown')}")

    # 提取参数
    rnn_size = config.get('rnn_size', 128)
    hidden_size = config.get('hidden_size', 32)
    dropout = config.get('dropout', 0.5)
    num_classes = len(config.get('class_labels', []))
    class_labels = config.get('class_labels', [])

    print(f"LSTM隐藏层大小: {rnn_size}")
    print(f"全连接层大小: {hidden_size}")
    print(f"Dropout率: {dropout}")
    print(f"类别数量: {num_classes}")
    print(f"类别标签: {', '.join(class_labels)}")

    # 创建图表
    fig, ax = plt.subplots(figsize=(15, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6)
    ax.axis('off')

    # 标题
    plt.title('LSTM模型架构图', fontsize=16, fontweight='bold', x=0.1, y=0.95, ha='left')

    # 定义层的位置
    positions = {
        'input': (2, 3),
        'lstm': (5, 3),
        'dropout': (7, 3),
        'dense': (9, 3),
        'output': (12, 3)
    }

    # 绘制输入层
    input_rect = patches.Rectangle((positions['input'][0]-0.8, positions['input'][1]-1.5),
                                   1.6, 3, linewidth=1, edgecolor='black', facecolor='lightblue')
    ax.add_patch(input_rect)
    ax.text(positions['input'][0], positions['input'][1], 'Input\n(特征向量)',
            ha='center', va='center', fontsize=10)
    ax.text(positions['input'][0], positions['input'][1]-2.2, '输入层', ha='center', va='center', fontsize=9)

    # 绘制LSTM层
    lstm_rect = patches.Rectangle((positions['lstm'][0]-1, positions['lstm'][1]-1.5),
                                  2, 3, linewidth=1, edgecolor='black', facecolor='lightgreen')
    ax.add_patch(lstm_rect)
    ax.text(positions['lstm'][0], positions['lstm'][1], f'LSTM\n({rnn_size} units)',
            ha='center', va='center', fontsize=10)
    ax.text(positions['lstm'][0], positions['lstm'][1]-2.2, 'LSTM层', ha='center', va='center', fontsize=9)

    # 绘制Dropout层
    dropout_rect = patches.Rectangle((positions['dropout'][0]-0.6, positions['dropout'][1]-1),
                                    1.2, 2, linewidth=1, edgecolor='black', facecolor='lightyellow')
    ax.add_patch(dropout_rect)
    ax.text(positions['dropout'][0], positions['dropout'][1], f'Dropout\n({dropout})',
            ha='center', va='center', fontsize=10)
    ax.text(positions['dropout'][0], positions['dropout'][1]-1.8, 'Dropout层', ha='center', va='center', fontsize=9)

    # 绘制全连接层
    dense_rect = patches.Rectangle((positions['dense'][0]-0.8, positions['dense'][1]-1.5),
                                  1.6, 3, linewidth=1, edgecolor='black', facecolor='lightpurple')
    ax.add_patch(dense_rect)
    ax.text(positions['dense'][0], positions['dense'][1], f'Dense\n({hidden_size} units)',
            ha='center', va='center', fontsize=10)
    ax.text(positions['dense'][0], positions['dense'][1]-2.2, '全连接层', ha='center', va='center', fontsize=9)

    # 绘制输出层
    output_rect = patches.Rectangle((positions['output'][0]-0.8, positions['output'][1]-1.5),
                                   1.6, 3, linewidth=1, edgecolor='black', facecolor='lightcoral')
    ax.add_patch(output_rect)
    ax.text(positions['output'][0], positions['output'][1], f'Softmax\n({num_classes} units)',
            ha='center', va='center', fontsize=10)
    ax.text(positions['output'][0], positions['output'][1]-2.2, '输出层', ha='center', va='center', fontsize=9)

    # 绘制连接线
    # 输入到LSTM
    ax.plot([positions['input'][0]+0.8, positions['lstm'][0]-1],
            [positions['input'][1]+1.5, positions['lstm'][1]+1.5], 'k-', lw=1)
    ax.plot([positions['input'][0]+0.8, positions['lstm'][0]-1],
            [positions['input'][1], positions['lstm'][1]], 'k-', lw=1)
    ax.plot([positions['input'][0]+0.8, positions['lstm'][0]-1],
            [positions['input'][1]-1.5, positions['lstm'][1]-1.5], 'k-', lw=1)

    # LSTM到Dropout
    ax.plot([positions['lstm'][0]+1, positions['dropout'][0]-0.6],
            [positions['lstm'][1]+1.5, positions['dropout'][1]+1], 'k-', lw=1)
    ax.plot([positions['lstm'][0]+1, positions['dropout'][0]-0.6],
            [positions['lstm'][1], positions['dropout'][1]], 'k-', lw=1)
    ax.plot([positions['lstm'][0]+1, positions['dropout'][0]-0.6],
            [positions['lstm'][1]-1.5, positions['dropout'][1]-1], 'k-', lw=1)

    # Dropout到全连接
    ax.plot([positions['dropout'][0]+0.6, positions['dense'][0]-0.8],
            [positions['dropout'][1]+1, positions['dense'][1]+1.5], 'k-', lw=1)
    ax.plot([positions['dropout'][0]+0.6, positions['dense'][0]-0.8],
            [positions['dropout'][1], positions['dense'][1]], 'k-', lw=1)
    ax.plot([positions['dropout'][0]+0.6, positions['dense'][0]-0.8],
            [positions['dropout'][1]-1, positions['dense'][1]-1.5], 'k-', lw=1)

    # 全连接到输出
    ax.plot([positions['dense'][0]+0.8, positions['output'][0]-0.8],
            [positions['dense'][1]+1.5, positions['output'][1]+1.5], 'k-', lw=1)
    ax.plot([positions['dense'][0]+0.8, positions['output'][0]-0.8],
            [positions['dense'][1], positions['output'][1]], 'k-', lw=1)
    ax.plot([positions['dense'][0]+0.8, positions['output'][0]-0.8],
            [positions['dense'][1]-1.5, positions['output'][1]-1.5], 'k-', lw=1)

    # 添加参数说明
    legend_text = f"模型参数说明:\n"\
                 f"- LSTM隐藏层大小: {rnn_size}\n"\
                 f"- 全连接层大小: {hidden_size}\n"\
                 f"- Dropout率: {dropout}\n"\
                 f"- 输出类别数: {num_classes}\n"\
                 f"- 类别标签: {', '.join(class_labels)}"

    ax.text(1, 0.5, legend_text, fontsize=9, ha='left', va='center',
            bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.7))

    # 调整布局
    plt.tight_layout()

    # 保存图片
    output_path = 'lstm_architecture_final.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"LSTM模型架构图已保存至: {output_path}")

    # 显示图片
    plt.show()

def get_nn_svg_parameters(config_path):
    """
    获取NN-SVG工具所需的参数设置

    Args:
        config_path (str): 配置文件路径
    """
    # 读取配置文件
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.load(f.read(), Loader=yaml.FullLoader)

    print("\n=== NN-SVG参数设置 ===")
    print("注意: NN-SVG主要用于CNN可视化，对于LSTM需要调整架构")
    print("\n建议参数设置:")
    print("1. 架构选择: 自定义")
    print("2. 隐藏层设置:")
    print(f"   - 第一层: LSTM ({config.get('rnn_size', 128)} units)")
    print(f"   - 第二层: Dropout ({config.get('dropout', 0.5)})")
    print(f"   - 第三层: Dense ({config.get('hidden_size', 32)} units)")
    print(f"   - 输出层: Softmax ({len(config.get('class_labels', []))} units)")
    print("\n3. 样式设置:")
    print("   - 颜色方案: 选择适合学术论文的配色")
    print("   - 连接线: 直线或曲线")
    print("   - 字体: 无衬线字体，大小适中")
    print("\n4. 导出设置:")
    print("   - 格式: SVG或PNG")
    print("   - 分辨率: 300 DPI以上")
    print("\n5. 注意事项:")
    print("   - NN-SVG可能不直接支持LSTM层的可视化")
    print("   - 可使用矩形表示LSTM层，并在图中标注参数")
    print("   - 确保图层顺序和连接关系正确")

if __name__ == "__main__":
    config_path = "configs/lstm.yaml"
    print("正在生成LSTM模型架构图...")
    generate_lstm_architecture(config_path)
    get_nn_svg_parameters(config_path)
