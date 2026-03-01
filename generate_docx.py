
from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

document = Document()

# Title
heading = document.add_heading('语音信号前端处理技术总结', 0)
heading.alignment = WD_ALIGN_PARAGRAPH.CENTER

document.add_paragraph('基于代码库: Speech-Emotion-Recognition')
document.add_paragraph('主要涉及文件: extract_feats/librosa.py')

# Content structure
sections = [
    {
        "title": "1. 短时傅里叶变换 (STFT)",
        "code_loc": "librosa.py:L16",
        "desc": "将时域信号转换为时频域信号，是后续许多频域特征计算的基础。",
        "formula": "X(m, k) = Σ[n=0 to N-1] x(n + mH) w(n) e^(-j2πkn/N)",
        "vars": [
            "X(m, k): 变换结果。表示在第 m 个时间帧中，第 k 个频率分量的复数数值。",
            "x(n): 原始音频信号的时域波形。",
            "m: 时间帧索引 (Time Frame Index)。",
            "k: 频率索引 (Frequency Bin Index)。",
            "n: 窗内采样点索引。",
            "H: 跳步长度 (Hop Length)。",
            "N: 帧长 (Frame Length / FFT Size)。",
            "w(n): 窗函数 (Window Function)。",
            "j: 虚数单位。"
        ],
        "benefits": [
            "非平稳转平稳：语音信号是随时间变化的，STFT 通过加窗分帧，让每一小段信号近似平稳。",
            "频域分析基础：它是后续计算频谱质心、色谱图、对比度等所有频域特征的地基。"
        ]
    },
    {
        "title": "2. 音高跟踪 (Pitch Tracking)",
        "code_loc": "librosa.py:L19",
        "desc": "使用 piptrack 方法估计音频的基频 (F0)。",
        "formula": "f_peak = f_k + 0.5 * (α - γ) / (α - 2β + γ)",
        "vars": [
            "f_peak: 修正后的精确频率 (Hz)。",
            "k: 频谱幅度最大的那个整数索引。",
            "f_k: 整数索引 k 对应的中心频率。",
            "β: 峰值幅度，即索引 k 处的幅度值 |X(k)|。",
            "α: 左侧幅度，即索引 k-1 处的幅度值。",
            "γ: 右侧幅度，即索引 k+1 处的幅度值。"
        ],
        "benefits": [
            "捕捉语调变化：音高（基频 F0）是表现情感最重要的韵律特征之一。",
            "情感区分：兴奋、愤怒通常伴随着高音高和剧烈的音高波动；悲伤、冷静则音高较低且平稳。"
        ]
    },
    {
        "title": "3. 频谱质心 (Spectral Centroid)",
        "code_loc": "librosa.py:L32",
        "desc": "描述声音的“明亮度”，即频谱重心的位置。",
        "formula": "C_t = (Σ[k] f(k) |X_t(k)|) / (Σ[k] |X_t(k)|)",
        "vars": [
            "C_t: 第 t 帧的频谱质心频率 (Hz)。",
            "k: 频率索引。",
            "f(k): 第 k 个频点对应的物理频率 (Hz)。",
            "|X_t(k)|: 频谱幅度。在第 t 帧中，第 k 个频率的能量大小（权重）。"
        ],
        "benefits": [
            "描述音色明暗：它表示频谱能量的中心位置。",
            "反映紧张度：质心频率越高，声音越“尖锐”或“明亮”；质心越低，声音越“沉闷”。"
        ]
    },
    {
        "title": "4. 频谱平坦度 (Spectral Flatness)",
        "code_loc": "librosa.py:L39",
        "desc": "衡量频谱是像噪声（平坦）还是像乐音（有峰值）。",
        "formula": "Flatness = exp((1/K) * Σ[k=0 to K-1] ln|X(k)|^2) / ((1/K) * Σ[k=0 to K-1] |X(k)|^2)",
        "vars": [
            "Flatness: 平坦度值。范围 [0, 1]。",
            "K: 有效频率频点的总数。",
            "|X(k)|^2: 功率谱，即幅度的平方。",
            "分子: 功率谱的几何平均数。",
            "分母: 功率谱的算术平均数。"
        ],
        "benefits": [
            "区分噪声与乐音：衡量频谱是像白噪声一样平坦还是像正弦波一样集中。",
            "捕捉非语言声音：叹气、急促呼吸等非清浊音成分通常具有较高的平坦度。"
        ]
    },
    {
        "title": "5. 梅尔频率倒谱系数 (MFCC)",
        "code_loc": "librosa.py:L42",
        "desc": "模拟人耳听觉特性的倒谱特征。",
        "formula": "Mel(f) = 2595 * log10(1 + f/700)\nc_n = Σ[m=0 to M-1] S(m) cos(πn(m + 0.5)/M)",
        "vars": [
            "Mel(f): 梅尔频率。",
            "f: 赫兹频率。",
            "c_n: 第 n 个 MFCC 系数。",
            "M: 梅尔滤波器组个数。",
            "m: 滤波器组的索引。",
            "S(m): 对数梅尔能量。"
        ],
        "benefits": [
            "模拟人耳听觉：它是目前最有效的语音特征，模仿人耳对低频敏感、高频不敏感的特性。",
            "分离声道特征：去除了基频的影响，专注于提取声道形状（共振峰）的信息。"
        ]
    },
    {
        "title": "6. 色谱图 (Chroma)",
        "code_loc": "librosa.py:L47",
        "desc": "将频谱能量映射到 12 个音级上，反映和声特征。",
        "formula": "（将 STFT 的频率轴按对数尺度折叠到一个八度内）",
        "vars": [
            "无特定复杂公式，主要为频带映射。"
        ],
        "benefits": [
            "鲁棒性强：将频谱映射到 12 个音级上。",
            "忽略绝对音高差异：关注能量在八度内的相对分布，克服不同说话人基频差异的影响。"
        ]
    },
    {
        "title": "7. 梅尔频谱 (Mel Spectrogram)",
        "code_loc": "librosa.py:L50",
        "desc": "经过梅尔滤波器组处理后的频谱图。",
        "formula": "S_Mel(m) = Σ[k] |X(k)|^2 H_m(k)",
        "vars": [
            "S_Mel(m): 第 m 个梅尔频带的能量。",
            "|X(k)|^2: 线性频率轴上的功率谱能量。",
            "H_m(k): 滤波器组权重。"
        ],
        "benefits": [
            "保留更多细节：相比 MFCC，梅尔频谱保留了特征之间的相关性。",
            "深度学习友好：非常适合作为 CNN 等深度神经网络的输入。"
        ]
    },
    {
        "title": "8. 频谱对比度 (Spectral Contrast)",
        "code_loc": "librosa.py:L53",
        "desc": "计算子频带中的谱峰和谱谷之间的能量差。",
        "formula": "Contrast_j = log(Peak_j) - log(Valley_j)",
        "vars": [
            "j: 子频带索引。",
            "Peak_j: 第 j 个子频带内的最大能量值。",
            "Valley_j: 第 j 个子频带内的最小能量值。"
        ],
        "benefits": [
            "抗噪能力：波峰波谷的相对对比度相对稳定。",
            "描述声音纹理：能很好地描述声音的“清晰度”和“粗糙度”。"
        ]
    },
    {
        "title": "9. 过零率 (Zero Crossing Rate)",
        "code_loc": "librosa.py:L56",
        "desc": "信号符号变化的速率。",
        "formula": "ZCR = (1/(T-1)) * Σ[t=1 to T-1] I{x_t * x_{t-1} < 0}",
        "vars": [
            "T: 当前帧的总采样点数。",
            "t: 时间点索引。",
            "x_t: 当前时刻 t 的信号幅值。",
            "I{...}: 指示函数，条件满足时取 1，否则取 0。"
        ],
        "benefits": [
            "区分清浊音：浊音频率低，过零率低；清音频率高，过零率高。",
            "反映语速与急促度：愤怒或恐惧时，语速变快，清音出现频率增加，过零率会显著升高。"
        ]
    },
    {
        "title": "10. 均方根能量 (RMSE)",
        "code_loc": "librosa.py:L64",
        "desc": "描述音频帧的能量大小。",
        "formula": "RMS_t = sqrt((1/K) * Σ[k=0 to K-1] |X_t(k)|^2)",
        "vars": [
            "RMS_t: 第 t 帧的均方根能量值。",
            "K: 频率频点总数。",
            "|X_t(k)|^2: 第 t 帧第 k 个频点的能量（功率）。"
        ],
        "benefits": [
            "直观反映响度：直接描述声音的能量大小。",
            "情感强度指示器：区分“强”情感和“弱”情感最直接的指标。"
        ]
    }
]

# Loop to add sections
for section in sections:
    document.add_heading(section["title"], level=1)
    
    p = document.add_paragraph()
    p.add_run("代码位置: ").bold = True
    p.add_run(section["code_loc"])
    
    p = document.add_paragraph()
    p.add_run("说明: ").bold = True
    p.add_run(section["desc"])
    
    p = document.add_paragraph()
    p.add_run("数学公式: ").bold = True
    p.add_run("\n" + section["formula"]).italic = True
    
    p = document.add_paragraph()
    p.add_run("变量含义:").bold = True
    for var in section["vars"]:
        document.add_paragraph(var, style='List Bullet')
        
    p = document.add_paragraph()
    p.add_run("好处:").bold = True
    for benefit in section["benefits"]:
        document.add_paragraph(benefit, style='List Bullet')

document.save('Speech_Signal_Processing_Summary.docx')
