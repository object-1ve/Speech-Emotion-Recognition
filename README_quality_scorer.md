# 智能客服质量打分系统使用说明

## 系统概述

本系统基于语音情感识别技术，对客服通话录音进行智能质量评分。系统通过分析语音中的情感类别，综合多个维度对客服服务质量进行量化评估。

## 功能模块

### 1. 语音数据预处理模块
- 使用Librosa库提取音频特征
- 支持多种音频格式（.wav, .mp3等）
- 自动进行特征标准化

### 2. 情感特征提取模块
- 基于训练好的LSTM模型进行情感识别
- 输出5种情感类别的概率分布
- 情感类别：angry, happy, neutral, sad, surprised

### 3. 情感分类模块
- 加载预训练的情感识别模型
- 对输入音频进行实时情感分类
- 提供情感概率和预测标签

### 4. 质量评分计算模块
- 根据情感概率计算加权得分
- 综合积极、消极、中性情绪比例
- 生成0-100分的质量评分

## 情感权重配置

系统为每种情感类别设定了不同的权重，反映其对客服质量的影响：

| 情感类别 | 权重 | 说明 |
|---------|------|------|
| happy | 0.40 | 开心情绪权重最高，代表客户满意度高 |
| neutral | 0.30 | 中性情绪权重中等，代表正常服务状态 |
| surprised | 0.15 | 惊讶情绪权重较低，可能是正面或中性 |
| sad | 0.10 | 悲伤情绪权重很低，表示客户可能不满 |
| angry | 0.05 | 愤怒情绪权重最低，表示客户严重不满 |

## 评分标准

| 得分范围 | 等级 | 说明 |
|---------|------|------|
| 90-100分 | 优秀 (A) | 客服服务质量优秀，客户满意度高 |
| 80-89分 | 良好 (B) | 客服服务质量良好，客户满意度较高 |
| 70-79分 | 中等 (C) | 客服服务质量中等，需要进一步提升 |
| 60-69分 | 及格 (D) | 客服服务质量及格，存在改进空间 |
| 0-59分 | 不及格 (E) | 客服服务质量不及格，需要重点关注 |

## 使用方法

### 方法1：单个音频评分

```python
from customer_service_quality_scorer import CustomerServiceQualityScorer
from utils import parse_opt

# 加载配置
config = parse_opt()

# 创建评分系统
scorer = CustomerServiceQualityScorer(config)

# 对单个音频进行评分
audio_path = "path/to/customer_service_audio.wav"
quality_score = scorer.score_audio(audio_path, save_report=True)

# 查看评分结果
print(f"总体得分: {quality_score.overall_score:.2f}")
print(f"加权得分: {quality_score.weighted_score:.4f}")
print(f"积极情绪比例: {quality_score.positive_ratio:.4f}")
print(f"消极情绪比例: {quality_score.negative_ratio:.4f}")
```

### 方法2：批量音频评分

```python
from customer_service_quality_scorer import CustomerServiceQualityScorer
from utils import parse_opt

# 加载配置
config = parse_opt()

# 创建评分系统
scorer = CustomerServiceQualityScorer(config)

# 批量评分
audio_paths = [
    "path/to/audio1.wav",
    "path/to/audio2.wav",
    "path/to/audio3.wav"
]

df = scorer.score_batch(audio_paths)

# 查看评分结果
print(df)
```

### 方法3：自定义情感权重

```python
from customer_service_quality_scorer import CustomerServiceQualityScorer
from utils import parse_opt

# 加载配置
config = parse_opt()

# 自定义情感权重
custom_weights = {
    'happy': 0.5,      # 提高开心情绪权重
    'neutral': 0.25,     # 降低中性情绪权重
    'surprised': 0.1,    # 降低惊讶情绪权重
    'sad': 0.1,          # 保持悲伤情绪权重
    'angry': 0.05       # 保持愤怒情绪权重
}

# 创建评分系统
scorer = CustomerServiceQualityScorer(config, emotion_weights=custom_weights)

# 进行评分
audio_path = "path/to/customer_service_audio.wav"
quality_score = scorer.score_audio(audio_path, save_report=True)
```

## 命令行使用

### 运行测试

```bash
# 激活虚拟环境
venv\Scripts\activate

# 运行测试程序
python customer_service_quality_scorer.py
```

### 使用自定义配置

```bash
# 使用特定配置文件
python customer_service_quality_scorer.py --config configs/customer_service.yaml
```

## 输出说明

### 1. 控制台输出

系统会在控制台输出详细的评分报告，包括：
- 总体评分和等级
- 各情感维度的得分
- 情绪分布比例
- 质量分析和改进建议

### 2. 评分报告文件

对于单个音频评分，系统会生成一个文本报告文件：
- 文件名：`{原音频文件名}_quality_report.txt`
- 内容：详细的评分报告

### 3. 批量评分结果

对于批量评分，系统会生成一个CSV文件：
- 文件名：`batch_quality_scores.csv`
- 内容：所有音频的评分结果汇总

## 评分报告示例

```
================================================================================
智能客服质量评分报告
================================================================================

音频文件: customer_service_001.wav

--------------------------------------------------------------------------------
一、总体评分
--------------------------------------------------------------------------------
客服质量得分: 78.45 / 100
加权得分: 0.7845
评分等级: 中等 (C)

--------------------------------------------------------------------------------
二、情感维度得分
--------------------------------------------------------------------------------
ANGRY:
  情感概率: 0.0523 (5.23%)
  权重系数: 0.05
  贡献得分: 0.0026

HAPPY:
  情感概率: 0.4231 (42.31%)
  权重系数: 0.40
  贡献得分: 0.1692

NEUTRAL:
  情感概率: 0.3124 (31.24%)
  权重系数: 0.30
  贡献得分: 0.0937

SAD:
  情感概率: 0.0892 (8.92%)
  权重系数: 0.10
  贡献得分: 0.0089

SURPRISED:
  情感概率: 0.1230 (12.30%)
  权重系数: 0.15
  贡献得分: 0.0185

--------------------------------------------------------------------------------
三、情绪分布
--------------------------------------------------------------------------------
积极情绪比例: 0.5461 (54.61%)
消极情绪比例: 0.1415 (14.15%)
中性情绪比例: 0.3124 (31.24%)

--------------------------------------------------------------------------------
四、质量分析
--------------------------------------------------------------------------------
客服服务质量中等，客户满意度一般，需要进一步提升服务技巧。

改进建议:
- 积极情绪比例偏低，建议提升服务热情和客户互动质量
- 中性情绪比例过高，建议增加个性化服务和情感投入

================================================================================
```

## 测试用例

### 测试用例1：高质量服务

```python
# 模拟高质量服务的情感分布
# happy: 60%, neutral: 30%, surprised: 10%
# 预期得分: 85-95分
```

### 测试用例2：中等质量服务

```python
# 模拟中等质量服务的情感分布
# happy: 40%, neutral: 40%, sad: 10%, surprised: 10%
# 预期得分: 70-80分
```

### 测试用例3：低质量服务

```python
# 模拟低质量服务的情感分布
# angry: 30%, sad: 30%, neutral: 30%, happy: 10%
# 预期得分: 30-50分
```

### 测试用例4：极端情况

```python
# 模拟极端情况的情感分布
# angry: 80%, sad: 15%, neutral: 5%
# 预期得分: 10-20分
```

## 代码结构

```
customer_service_quality_scorer.py
├── EmotionScore (数据类)
│   └── 情感评分数据
├── QualityScore (数据类)
│   └── 客服质量评分结果
├── CustomerServiceQualityScorer (主类)
│   ├── __init__()           # 初始化
│   ├── preprocess_audio()    # 语音预处理
│   ├── extract_emotion_features()  # 情感特征提取
│   ├── calculate_emotion_score()    # 情感得分计算
│   ├── calculate_quality_score()    # 质量评分计算
│   ├── generate_score_report()      # 生成评分报告
│   ├── score_audio()               # 单个音频评分
│   └── score_batch()              # 批量音频评分
└── test_quality_scorer()    # 测试函数
```

## 依赖项

- Python 3.7+
- numpy
- pandas
- librosa
- tensorflow/keras
- 项目其他模块（extract_feats, models, utils）

## 注意事项

1. **模型要求**：需要先训练好情感识别模型，并保存到checkpoints目录
2. **音频格式**：支持.wav格式，其他格式需要先转换
3. **音频时长**：建议音频时长在5-60秒之间
4. **评分权重**：可以根据实际业务需求调整情感权重
5. **批量处理**：批量评分时建议分批处理，避免内存溢出

## 扩展功能

### 1. 添加更多情感类别

修改配置文件中的class_labels，并重新训练模型。

### 2. 自定义评分标准

修改calculate_quality_score方法中的评分逻辑。

### 3. 添加时间维度分析

可以分析通话过程中情感变化趋势。

### 4. 集成到实际系统

可以将评分系统集成到客服管理系统，实现自动化评分。

## 常见问题

### Q1: 如何提高评分准确性？
A: 使用更多标注数据训练情感识别模型，调整情感权重以符合实际业务需求。

### Q2: 评分结果如何解读？
A: 查看评分报告中的质量分析和改进建议部分，根据情绪分布调整服务策略。

### Q3: 支持实时评分吗？
A: 当前版本支持离线评分，实时评分需要进一步开发。

### Q4: 如何自定义评分权重？
A: 在创建CustomerServiceQualityScorer时传入custom_weights参数。

## 联系方式

如有问题或建议，请联系开发团队。
