import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.lines as lines
from matplotlib.collections import PatchCollection

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

def draw_cnn_structure():
    """
    绘制卷积神经网络结构图，用于论文展示
    """
    # 创建图表
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5)
    ax.axis('off')

    # 标题
    plt.title('2.8.1 卷积神经网络', fontsize=14, fontweight='bold', x=0.1, y=0.95, ha='left')

    # 定义层的位置
    positions = {
        'input': (1, 2.5),
        'conv1': (3, 2.5),
        'pool1': (4.5, 2.5),
        'conv2': (6, 2.5),
        'pool2': (7.5, 2.5),
        'fc': (9, 2.5),
        'softmax': (10.5, 2.5)
    }

    # 绘制输入层
    input_rect = patches.Rectangle((positions['input'][0]-0.4, positions['input'][1]-1),
                                   0.8, 2, linewidth=1, edgecolor='black', facecolor='lightblue')
    ax.add_patch(input_rect)
    ax.text(positions['input'][0], positions['input'][1]-1.5, 'Input', ha='center', va='center')

    # 绘制卷积层1
    conv1_rects = []
    for i in range(3):
        y_offset = 0.8 - i * 0.6
        rect = patches.Rectangle((positions['conv1'][0]-0.3, positions['conv1'][1]+y_offset-0.2),
                               0.6, 0.4, linewidth=1, edgecolor='black', facecolor='lightblue')
        conv1_rects.append(rect)
        ax.add_patch(rect)

    # 添加卷积核
    conv1_kernel = patches.Rectangle((positions['conv1'][0], positions['conv1'][1]+0.3),
                                   0.2, 0.2, linewidth=1, edgecolor='black', facecolor='blue')
    ax.add_patch(conv1_kernel)
    ax.text(positions['conv1'][0], positions['conv1'][1]-1.5, 'Conv 1', ha='center', va='center')

    # 绘制池化层1
    pool1_rects = []
    for i in range(3):
        y_offset = 0.8 - i * 0.6
        rect = patches.Rectangle((positions['pool1'][0]-0.3, positions['pool1'][1]+y_offset-0.2),
                               0.6, 0.4, linewidth=1, edgecolor='black', facecolor='lightblue')
        pool1_rects.append(rect)
        ax.add_patch(rect)

    # 添加池化标记
    pool1_mark = patches.Rectangle((positions['pool1'][0], positions['pool1'][1]+0.3),
                                   0.2, 0.2, linewidth=1, edgecolor='black', facecolor='green')
    ax.add_patch(pool1_mark)
    ax.text(positions['pool1'][
0], positions['pool1'][1]-1.5, 'Pool 1', ha='center', va='center')

    # 绘制卷积层2
    conv2_rects = []
    for i in range(3):
        y_offset = 0.8 - i * 0.6
        rect = patches.Rectangle((positions['conv2'][0]-0.3, positions['conv2'][1]+y_offset-0.2),
                               0.6, 0.4, linewidth=1, edgecolor='black', facecolor='lightblue')
        conv2_rects.append(rect)
        ax.add_patch(rect)

    # 添加卷积核
    conv2_kernel = patches.Rectangle((positions['conv2'][0], positions['conv2'][1]+0.3),
                                   0.2, 0.2, linewidth=1, edgecolor='black', facecolor='green')
    ax.add_patch(conv2_kernel)
    ax.text(positions['conv2'][0], positions['conv2'][1]-1.5, 'Conv 2', ha='center', va='center')

    # 绘制池化层2
    pool2_rects = []
    for i in range(3):
        y_offset = 0.8 - i * 0.6
        rect = patches.Rectangle((positions['pool2'][0]-0.3, positions['pool2'][1]+y_offset-0.2),
                               0.6, 0.4, linewidth=1, edgecolor='black', facecolor='lightblue')
        pool2_rects.append(rect)
        ax.add_patch(rect)

    # 添加池化标记
    pool2_mark = patches.Rectangle((positions['pool2'][0], positions['pool2'][1]+0.3),
                                   0.2, 0.2, linewidth=1, edgecolor='black', facecolor='green')
    ax.add_patch(pool2_mark)
    ax.text(positions['pool2'][0], positions['pool2'][1]-1.5, 'Pool 2', ha='center', va='center')

    # 绘制全连接层
    fc_rect = patches.Rectangle((positions['fc'][0]-0.3, positions['fc'][1]-0.8),
                               0.6, 1.6, linewidth=1, edgecolor='black', facecolor='lightblue')
    ax.add_patch(fc_rect)
    ax.text(positions['fc'][0], positions['fc'][1]-1.5, 'FC', ha='center', va='center')

    # 绘制输出层
    softmax_rect = patches.Rectangle((positions['softmax'][0]-0.3, positions['softmax'][1]-0.8),
                                   0.6, 1.6, linewidth=1, edgecolor='black', facecolor='lightblue')
    ax.add_patch(softmax_rect)
    ax.text(positions['softmax'][0], positions['softmax'][1]-1.5, 'Softmax', ha='center', va='center')

    # 绘制连接线
    # 输入到Conv1
    ax.plot([positions['input'][0]+0.4, positions['conv1'][0]-0.3], [positions['input'][1], positions['conv1'][1]+0.8], 'k-')
    ax.plot([positions['input'][0]+0.4, positions['conv1'][0]-0.3], [positions['input'][1], positions['conv1'][1]+0.2], 'k-')
    ax.plot([positions['input'][0]+0.4, positions['conv1'][0]-0.3], [positions['input'][1], positions['conv1'][1]-0.4], 'k-')

    # Conv1到Pool1
    for i in range(3):
        y_offset = 0.8 - i * 0.6
        ax.plot([positions['conv1'][0]+0.3, positions['pool1'][0]-0.3],
                [positions['conv1'][1]+y_offset, positions['pool1'][1]+y_offset], 'k-')

    # Pool1到Conv2
    for i in range(3):
        y_offset = 0.8 - i * 0.6
        ax.plot([positions['pool1'][0]+0.3, positions['conv2'][0]-0.3],
                [positions['pool1'][1]+y_offset, positions['conv2'][1]+y_offset], 'k-')

    # Conv2到Pool2
    for i in range(3):
        y_offset = 0.8 - i * 0.6
        ax.plot([positions['conv2'][0]+0.3, positions['pool2'][0]-0.3],
                [positions['conv2'][1]+y_offset, positions['pool2'][1]+y_offset], 'k-')

    # Pool2到FC
    ax.plot([positions['pool2'][0]+0.3, positions['fc'][0]-0.3], [positions['pool2'][1]+0.8, positions['fc'][1]+0.8], 'k-')
    ax.plot([positions['pool2'][0]+0.3, positions['fc'][0]-0.3], [positions['pool2'][1]+0.2, positions['fc'][1]], 'k-')
    ax.plot([positions['pool2'][0]+0.3, positions['fc'][0]-0.3], [positions['pool2'][1]-0.4, positions['fc'][1]-0.8], 'k-')

    # FC到Softmax
    ax.plot([positions['fc'][0]+0.3, positions['softmax'][0]-0.3], [positions['fc'][1]+0.8, positions['softmax'][1]+0.8], 'k-')
    ax.plot([positions['fc'][0]+0.3, positions['softmax'][0]-0.3], [positions['fc'][1], positions['softmax'][1]], 'k-')
    ax.plot([positions['fc'][0]+0.3, positions['softmax'][0]-0.3], [positions['fc'][1]-0.8, positions['softmax'][1]-0.8], 'k-')

    # 调整布局
    plt.tight_layout()

    # 保存图片
    output_path = 'cnn_structure.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"卷积神经网络结构图已保存至: {output_path}")

    # 显示图片
    plt.show()

def draw_lstm_structure():
    """
    绘制LSTM网络结构图，用于论文展示
    """
    # 创建图表
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5)
    ax.axis('off')

    # 标题
    plt.title('2.8.2 长短期记忆网络', fontsize=14, fontweight='bold', x=0.1, y=0.95, ha='left')

    # 定义层的位置
    positions = {
        'input': (1, 2.5),
        'lstm1': (3, 2.5),
        'dropout1': (4.5, 2.5),
        'lstm2': (6, 2.5),
        'dropout2': (7.5, 2.5),
        'fc': (9, 2.5),
        'softmax': (10.5, 2.5)
    }

    # 绘制输入层
    input_rect = patches.Rectangle((positions['input'][0]-0.4, positions['input'][1]-1),
                                   0.8, 2, linewidth=1, edgecolor='black', facecolor='lightblue')
    ax.add_patch(input_rect)
    ax.text(positions['input'][0], positions['input'][1]-1.5, 'Input', ha='center', va='center')

    # 绘制LSTM层1
    lstm1_rect = patches.Rectangle((positions['lstm1'][0]-0.4, positions['lstm1'][1]-0.8),
                                   0.8, 1.6, linewidth=1, edgecolor='black', facecolor='lightgreen')
    ax.add_patch(lstm1_rect)
    ax.text(positions['lstm1'][0], positions['lstm1'][1], 'LSTM', ha='center', va='center')
    ax.text(positions['lstm1'][0], positions['lstm1'][1]-1.5, 'LSTM 1', ha='center', va='center')

    # 绘制Dropout层1
    dropout1_rect = patches.Rectangle((positions['dropout1'][0]-0.3, positions['dropout1'][1]-0.5),
                                   0.6, 1, linewidth=1, edgecolor='black', facecolor='lightyellow')
    ax.add_patch(dropout1_rect)
    ax.text(positions['dropout1'][0], positions['dropout1'][1], 'Dropout', ha='center', va='center')
    ax.text(positions['dropout1'][0], positions['dropout1'][1]-1.5, 'Dropout 1', ha='center', va='center')

    # 绘制LSTM层2
    lstm2_rect = patches.Rectangle((positions['lstm2'][0]-0.4, positions['lstm2'][1]-0.8),
                                   0.8, 1.6, linewidth=1, edgecolor='black', facecolor='lightgreen')
    ax.add_patch(lstm2_rect)
    ax.text(positions['lstm2'][0], positions['lstm2'][1], 'LSTM', ha='center', va='center')
    ax.text(positions['lstm2'][0], positions['lstm2'][1]-1.5, 'LSTM 2', ha='center', va='center')

    # 绘制Dropout层2
    dropout2_rect = patches.Rectangle((positions['dropout2'][0]-0.3, positions['dropout2'][1]-0.5),
                                   0.6, 1, linewidth=1, edgecolor='black', facecolor='lightyellow')
    ax.add_patch(dropout2_rect)
    ax.text(positions['dropout2'][0], positions['dropout2'][1], 'Dropout', ha='center', va='center')
    ax.text(positions['dropout2'][0], positions['dropout2'][1]-1.5, 'Dropout 2', ha='center', va='center')

    # 绘制全连接层
    fc_rect = patches.Rectangle((positions['fc'][0]-0.3, positions['fc'][1]-0.8),
                               0.6, 1.6, linewidth=1, edgecolor='black', facecolor='lightblue')
    ax.add_patch(fc_rect)
    ax.text(positions['fc'][0], positions['fc'][1], 'FC', ha='center', va='center')
    ax.text(positions['fc'][0], positions['fc'][1]-1.5, '全连接层', ha='center', va='center')

    # 绘制输出层
    softmax_rect = patches.Rectangle((positions['softmax'][0]-0.3, positions['softmax'][1]-0.8),
                                   0.6, 1.6, linewidth=1, edgecolor='black', facecolor='lightblue')
    ax.add_patch(softmax_rect)
    ax.text(positions['softmax'][0], positions['softmax'][1], 'Softmax', ha='center', va='center')
    ax.text(positions['softmax'][0], positions['softmax'][1]-1.5, '输出层', ha='center', va='center')

    # 绘制连接线
    # 输入到LSTM1
    ax.plot([positions['input'][0]+0.4, positions['lstm1'][0]-0.4], [positions['input'][1]+1, positions['lstm1'][1]+0.8], 'k-')
    ax.plot([positions['input'][0]+0.4, positions['lstm1'][0]-0.4], [positions['input'][1], positions['lstm1'][1]], 'k-')
    ax.plot([positions['input'][0]+0.4, positions['lstm1'][0]-0.4], [positions['input'][1]-1, positions['lstm1'][1]-0.8], 'k-')

    # LSTM1到Dropout1
    ax.plot([positions['lstm1'][0]+0.4, positions['dropout1'][0]-0.3], [positions['lstm1'][1]+0.8, positions['dropout1'][1]+0.5], 'k-')
    ax.plot([positions['lstm1'][0]+0.4, positions['dropout1'][0]-0.3], [positions['lstm1'][1], positions['dropout1'][1]], 'k-')
    ax.plot([positions['lstm1'][0]+0.4, positions['dropout1'][0]-0.3], [positions['lstm1'][1]-0.8, positions['dropout1'][1]-0.5], 'k-')

    # Dropout1到LSTM2
    ax.plot([positions['dropout1'][0]+0.3, positions['lstm2'][0]-0.4], [positions['dropout1'][1]+0.5, positions['lstm2'][1]+0.8], 'k-')
    ax.plot([positions['dropout1'][0]+0.3, positions['lstm2'][0]-0.4], [positions['dropout1'][1], positions['lstm2'][1]], 'k-')
    ax.plot([positions['dropout1'][0]+0.3, positions['lstm2'][0]-0.4], [positions['dropout1'][1]-0.5, positions['lstm2'][1]-0.8], 'k-')

    # LSTM2到Dropout2
    ax.plot([positions['lstm2'][0]+0.4, positions['dropout2'][0]-0.3], [positions['lstm2'][1]+0.8, positions['dropout2'][1]+0.5], 'k-')
    ax.plot([positions['lstm2'][0]+0.4, positions['dropout2'][0]-0.3], [positions['lstm2'][1], positions['dropout2'][1]], 'k-')
    ax.plot([positions['lstm2'][0]+0.4, positions['dropout2'][0]-0.3], [positions['lstm2'][1]-0.8, positions['dropout2'][1]-0.5], 'k-')

    # Dropout2到FC
    ax.plot([positions['dropout2'][0]+0.3, positions['fc'][0]-0.3], [positions['dropout2'][1]+0.5, positions['fc'][1]+0.8], 'k-')
    ax.plot([positions['dropout2'][0]+0.3, positions['fc'][0]-0.3], [positions['dropout2'][1], positions['fc'][1]], 'k-')
    ax.plot([positions['dropout2'][0]+0.3, positions['fc'][0]-0.3], [positions['dropout2'][1]-0.5, positions['fc'][1]-0.8], 'k-')

    # FC到Softmax
    ax.plot([positions['fc'][0]+0.3, positions['softmax'][0]-0.3], [positions['fc'][1]+0.8, positions['softmax'][1]+0.8], 'k-')
    ax.plot([positions['fc'][0]+0.3, positions['softmax'][0]-0.3], [positions['fc'][1], positions['softmax'][1]], 'k-')
    ax.plot([positions['fc'][0]+0.3, positions['softmax'][0]-0.3], [positions['fc'][1]-0.8, positions['softmax'][1]-0.8], 'k-')

    # 调整布局
    plt.tight_layout()

    # 保存图片
    output_path = 'lstm_structure.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"LSTM网络结构图已保存至: {output_path}")

    # 显示图片
    plt.show()

if __name__ == "__main__":
    print("生成卷积神经网络结构图...")
    draw_cnn_structure()

    print("\n生成LSTM网络结构图...")
    draw_lstm_structure()
