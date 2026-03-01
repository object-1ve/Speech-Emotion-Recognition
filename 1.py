import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import os

# 设置matplotlib后端为Agg，避免显示问题
plt.switch_backend('Agg')

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

def plot_mfcc(audio_path, n_mfcc=50):
    """
    提取并绘制音频的MFCC特征图

    Args:
        audio_path (str): 音频文件路径
        n_mfcc (int): MFCC特征数量
    """
    try:
        # 检查文件是否存在
        if not os.path.exists(audio_path):
            print(f"错误: 文件不存在: {audio_path}")
            return

        # 加载音频文件
        print(f"正在加载音频文件: {audio_path}")
        y, sr = librosa.load(audio_path, sr=None)
        print(f"音频采样率: {sr} Hz")
        print(f"音频时长: {len(y)/sr:.2f} 秒")

        # 提取MFCC特征
        print("正在提取MFCC特征...")
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
        print(f"MFCC特征形状: {mfccs.shape}")
        print(f"特征维度: {mfccs.shape[0]}")
        print(f"时间帧数量: {mfccs.shape[1]}")

        # 绘制MFCC特征图
        print("正在绘制MFCC特征图...")
        plt.figure(figsize=(12, 6))
        librosa.display.specshow(mfccs, sr=sr, x_axis='time')
        plt.colorbar(format='%+2.0f dB')
        plt.title('MFCC特征图')
        plt.xlabel('时间 (秒)')
        plt.ylabel('MFCC系数')
        plt.tight_layout()

        # 保存图像
        output_path = audio_path.replace('.wav', '_mfcc.png')
        plt.savefig(output_path, dpi=150)
        print(f"MFCC特征图已保存至: {output_path}")
        plt.close()

        print("MFCC特征图生成完成！")

    except Exception as e:
        print(f"错误: {str(e)}")

if __name__ == "__main__":
    # 默认使用数据集示例音频
    default_audio = rf"F:\000_download\all_in\GraduationThesis\0115\Speech-Emotion-Recognition\datasets\ESD_RAVDESS\angry\0001_000401.wav"

    # 或者使用自定义音频路径
    # audio_path = "path/to/your/audio.wav"

    print("正在提取并绘制MFCC特征图...")
    plot_mfcc(default_audio)
