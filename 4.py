import yaml
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import visualkeras
from PIL import ImageFont
import matplotlib.pyplot as plt

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

def visualize_lstm_model(config_path):
    """
    使用Visualkeras可视化LSTM模型
    
    Args:
        config_path (str): 配置文件路径
    """
    # 读取配置文件
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.load(f.read(), Loader=yaml.FullLoader)
    
    print(f"正在处理配置文件: {config_path}")
    print(f"模型类型: {config.get('model', 'unknown')}")
    
    # 提取模型参数
    rnn_size = config.get('rnn_size', 128)
    hidden_size = config.get('hidden_size', 32)
    dropout = config.get('dropout', 0.5)
    num_classes = len(config.get('class_labels', []))
    
    print(f"LSTM隐藏层大小: {rnn_size}")
    print(f"全连接层大小: {hidden_size}")
    print(f"Dropout率: {dropout}")
    print(f"类别数量: {num_classes}")
    
    # 构建LSTM模型
    model = Sequential()
    
    # 添加LSTM层
    model.add(LSTM(rnn_size, return_sequences=False, input_shape=(100, 1), name='lstm_layer'))
    
    # 添加Dropout层
    model.add(Dropout(dropout, name='dropout_layer'))
    
    # 添加全连接层
    model.add(Dense(hidden_size, activation='relu', name='dense_layer'))
    
    # 添加输出层
    model.add(Dense(num_classes, activation='softmax', name='output_layer'))
    
    # 编译模型
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    # 打印模型摘要
    model.summary()
    
    # 尝试使用Visualkeras可视化
    try:
        # 设置颜色映射
        color_map = {
            'LSTM': '#82ca9d',  # 绿色
            'Dropout': '#ffc658',  # 黄色
            'Dense': '#8884d8',  # 紫色
        }
        
        # 生成模型图
        print("\n正在生成模型可视化图...")
        
        # 方法1: 使用plot方法
        visualkeras.layered_view(model, 
                               to_file='lstm_model_visualkeras.png',
                               show_shapes=True,
                               show_layer_names=True,
                               layer_range=None,
                               color_map=color_map)
        
        print("模型可视化图已保存至: lstm_model_visualkeras.png")
        
        # 方法2: 生成更详细的图表
        plt.figure(figsize=(15, 10))
        
        # 显示模型结构
        print("\n模型层信息:")
        for i, layer in enumerate(model.layers):
            print(f"层 {i+1}: {layer.name} - {layer.output_shape}")
        
        # 尝试使用另一种可视化方式
        try:
            from tensorflow.keras.utils import plot_model
            plot_model(model, to_file='lstm_model_plot.png', show_shapes=True, show_layer_names=True)
            print("模型结构图已保存至: lstm_model_plot.png")
        except ImportError:
            print("警告: 无法使用plot_model，可能需要安装pydot和graphviz")
            
    except Exception as e:
        print(f"错误: {str(e)}")
        print("尝试使用替代方法...")
        
        # 替代方法: 手动绘制简单的模型图
        plt.figure(figsize=(12, 6))
        plt.title('LSTM模型结构', fontsize=16)
        plt.axis('off')
        
        # 绘制层
        layers = ['输入层', 'LSTM层\n(128)', 'Dropout层\n(0.5)', '全连接层\n(32)', f'输出层\n({num_classes})']
        positions = [1, 3, 5, 7, 9]
        
        for i, (layer_name, pos) in enumerate(zip(layers, positions)):
            plt.text(pos, 2.5, layer_name, ha='center', va='center', 
                    bbox=dict(boxstyle='round', facecolor='lightblue', edgecolor='black'))
            
            if i < len(layers) - 1:
                plt.arrow(pos + 0.5, 2.5, 1, 0, head_width=0.2, head_length=0.3, fc='black', ec='black')
        
        plt.tight_layout()
        plt.savefig('lstm_model_simple.png', dpi=150)
        print("简易模型图已保存至: lstm_model_simple.png")

if __name__ == "__main__":
    # 检查是否安装了visualkeras
    try:
        import visualkeras
        print("Visualkeras已安装")
    except ImportError:
        print("Visualkeras未安装，尝试安装...")
        import subprocess
        import sys
        subprocess.check_call([sys.executable, "-m", "pip", "install", "visualkeras"])
        print("Visualkeras安装完成")
    
    # 可视化模型
    config_path = "configs/lstm.yaml"
    print("正在使用Visualkeras可视化LSTM模型...")
    visualize_lstm_model(config_path)
