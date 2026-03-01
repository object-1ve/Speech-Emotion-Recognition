"""
智能客服质量打分系统测试用例

本文件基于predict.py的模板，用于验证客服质量打分系统的
准确性、可靠性和健壮性。
"""

import unittest
import os
import numpy as np
import tempfile
import shutil
from customer_service_quality_scorer import (
    CustomerServiceQualityScorer,
    EmotionScore,
    QualityScore
)
import utils


class TestEmotionScore(unittest.TestCase):
    """测试EmotionScore数据类"""

    def test_emotion_score_creation(self):
        """测试EmotionScore对象创建"""
        score = EmotionScore(
            emotion="happy",
            probability=0.85,
            count=1
        )
        self.assertEqual(score.emotion, "happy")
        self.assertEqual(score.probability, 0.85)
        self.assertEqual(score.count, 1)

    def test_emotion_score_default_count(self):
        """测试EmotionScore默认count值"""
        score = EmotionScore(
            emotion="neutral",
            probability=0.5
        )
        self.assertEqual(score.count, 0)


class TestQualityScore(unittest.TestCase):
    """测试QualityScore数据类"""

    def test_quality_score_creation(self):
        """测试QualityScore对象创建"""
        emotion_scores = {
            'happy': EmotionScore('happy', 0.6, 1),
            'neutral': EmotionScore('neutral', 0.3, 1),
            'sad': EmotionScore('sad', 0.1, 1)
        }

        quality_score = QualityScore(
            overall_score=75.5,
            emotion_scores=emotion_scores,
            weighted_score=0.755,
            positive_ratio=0.6,
            negative_ratio=0.1,
            neutral_ratio=0.3
        )

        self.assertEqual(quality_score.overall_score, 75.5)
        self.assertEqual(len(quality_score.emotion_scores), 3)
        self.assertEqual(quality_score.positive_ratio, 0.6)


class TestCustomerServiceQualityScorer(unittest.TestCase):
    """测试CustomerServiceQualityScorer类"""

    @classmethod
    def setUpClass(cls):
        """测试类初始化"""
        # 使用utils.parse_opt()加载配置，参考predict.py
        cls.config = utils.parse_opt()

        # 由于测试环境中可能没有训练好的模型，我们创建一个模拟模型
        # 实际使用时需要先训练模型
        try:
            cls.scorer = CustomerServiceQualityScorer(cls.config)
        except Exception as e:
            # 如果加载模型失败，创建一个模拟的scorer用于测试评分逻辑
            print(f"警告: 无法加载模型 ({str(e)})，使用模拟scorer进行测试")
            cls.scorer = CustomerServiceQualityScorer(cls.config)
            # 覆盖model属性为None，避免后续错误
            cls.scorer.model = None

    def test_scorer_initialization(self):
        """测试评分系统初始化"""
        self.assertIsNotNone(self.scorer)
        self.assertIsNotNone(self.scorer.emotion_weights)
        self.assertEqual(len(self.scorer.emotion_weights), 5)

    def test_emotion_weights(self):
        """测试情感权重配置"""
        weights = self.scorer.emotion_weights

        # 检查权重总和
        total_weight = sum(weights.values())
        self.assertAlmostEqual(total_weight, 1.0, places=2)

        # 检查各权重范围
        for emotion, weight in weights.items():
            self.assertGreater(weight, 0)
            self.assertLessEqual(weight, 1.0)

    def test_calculate_emotion_score(self):
        """测试情感得分计算"""
        emotion_probabilities = np.array([0.1, 0.4, 0.3, 0.1, 0.1])

        emotion_scores = self.scorer.calculate_emotion_score(emotion_probabilities)

        self.assertEqual(len(emotion_scores), 5)
        self.assertIn('happy', emotion_scores)
        self.assertIn('neutral', emotion_scores)
        self.assertIn('angry', emotion_scores)

        # 检查概率总和
        total_prob = sum(score.probability for score in emotion_scores.values())
        self.assertAlmostEqual(total_prob, 1.0, places=4)

    def test_calculate_quality_score_high_quality(self):
        """测试高质量服务的评分计算"""
        emotion_scores = {
            'happy': EmotionScore('happy', 0.6, 1),
            'neutral': EmotionScore('neutral', 0.3, 1),
            'surprised': EmotionScore('surprised', 0.1, 1),
            'sad': EmotionScore('sad', 0.0, 1),
            'angry': EmotionScore('angry', 0.0, 1)
        }

        quality_score = self.scorer.calculate_quality_score(emotion_scores)

        # 高质量服务应该得分较高
        self.assertGreater(quality_score.overall_score, 80)
        self.assertLess(quality_score.negative_ratio, 0.1)
        self.assertGreater(quality_score.positive_ratio, 0.5)

    def test_calculate_quality_score_low_quality(self):
        """测试低质量服务的评分计算"""
        emotion_scores = {
            'happy': EmotionScore('happy', 0.1, 1),
            'neutral': EmotionScore('neutral', 0.2, 1),
            'surprised': EmotionScore('surprised', 0.0, 1),
            'sad': EmotionScore('sad', 0.3, 1),
            'angry': EmotionScore('angry', 0.4, 1)
        }

        quality_score = self.scorer.calculate_quality_score(emotion_scores)

        # 低质量服务应该得分较低
        self.assertLess(quality_score.overall_score, 50)
        self.assertGreater(quality_score.negative_ratio, 0.5)
        self.assertLess(quality_score.positive_ratio, 0.2)

    def test_calculate_quality_score_neutral(self):
        """测试中性服务的评分计算"""
        emotion_scores = {
            'happy': EmotionScore('happy', 0.2, 1),
            'neutral': EmotionScore('neutral', 0.6, 1),
            'surprised': EmotionScore('surprised', 0.1, 1),
            'sad': EmotionScore('sad', 0.05, 1),
            'angry': EmotionScore('angry', 0.05, 1)
        }

        quality_score = self.scorer.calculate_quality_score(emotion_scores)

        # 中性服务应该得分中等
        self.assertGreater(quality_score.overall_score, 60)
        self.assertLess(quality_score.overall_score, 80)
        self.assertGreater(quality_score.neutral_ratio, 0.5)

    def test_generate_score_report(self):
        """测试评分报告生成"""
        emotion_scores = {
            'happy': EmotionScore('happy', 0.5, 1),
            'neutral': EmotionScore('neutral', 0.3, 1),
            'surprised': EmotionScore('surprised', 0.1, 1),
            'sad': EmotionScore('sad', 0.05, 1),
            'angry': EmotionScore('angry', 0.05, 1)
        }

        quality_score = self.scorer.calculate_quality_score(emotion_scores)
        report = self.scorer.generate_score_report(quality_score, "test_audio.wav")

        # 检查报告内容
        self.assertIn("智能客服质量评分报告", report)
        self.assertIn("总体评分", report)
        self.assertIn("情感维度得分", report)
        self.assertIn("情绪分布", report)
        self.assertIn("质量分析", report)
        self.assertIn("改进建议", report)

    def test_custom_emotion_weights(self):
        """测试自定义情感权重"""
        custom_weights = {
            'happy': 0.5,
            'neutral': 0.2,
            'surprised': 0.1,
            'sad': 0.1,
            'angry': 0.1
        }

        custom_scorer = CustomerServiceQualityScorer(
            self.config,
            emotion_weights=custom_weights
        )

        self.assertEqual(
            custom_scorer.emotion_weights,
            custom_weights
        )


class TestEdgeCases(unittest.TestCase):
    """测试边界情况"""

    def setUp(self):
        """测试用例初始化"""
        # 使用utils.parse_opt()加载配置，参考predict.py
        self.config = utils.parse_opt()

        # 创建scorer，如果模型加载失败则使用模拟scorer
        try:
            self.scorer = CustomerServiceQualityScorer(self.config)
        except Exception as e:
            print(f"警告: 无法加载模型 ({str(e)})，使用模拟scorer进行测试")
            self.scorer = CustomerServiceQualityScorer(self.config)
            self.scorer.model = None

    def test_all_positive_emotions(self):
        """测试全为积极情绪的情况"""
        emotion_scores = {
            'happy': EmotionScore('happy', 0.8, 1),
            'neutral': EmotionScore('neutral', 0.1, 1),
            'surprised': EmotionScore('surprised', 0.1, 1),
            'sad': EmotionScore('sad', 0.0, 1),
            'angry': EmotionScore('angry', 0.0, 1)
        }

        quality_score = self.scorer.calculate_quality_score(emotion_scores)

        # 应该得到最高分
        self.assertGreater(quality_score.overall_score, 90)

    def test_all_negative_emotions(self):
        """测试全为消极情绪的情况"""
        emotion_scores = {
            'happy': EmotionScore('happy', 0.0, 1),
            'neutral': EmotionScore('neutral', 0.1, 1),
            'surprised': EmotionScore('surprised', 0.0, 1),
            'sad': EmotionScore('sad', 0.5, 1),
            'angry': EmotionScore('angry', 0.4, 1)
        }

        quality_score = self.scorer.calculate_quality_score(emotion_scores)

        # 应该得到最低分
        self.assertLess(quality_score.overall_score, 30)

    def test_equal_emotion_distribution(self):
        """测试情绪分布均等的情况"""
        emotion_scores = {
            'happy': EmotionScore('happy', 0.2, 1),
            'neutral': EmotionScore('neutral', 0.2, 1),
            'surprised': EmotionScore('surprised', 0.2, 1),
            'sad': EmotionScore('sad', 0.2, 1),
            'angry': EmotionScore('angry', 0.2, 1)
        }

        quality_score = self.scorer.calculate_quality_score(emotion_scores)

        # 应该得到中等分数
        self.assertGreater(quality_score.overall_score, 50)
        self.assertLess(quality_score.overall_score, 70)


class TestIntegration(unittest.TestCase):
    """集成测试"""

    def setUp(self):
        """测试用例初始化"""
        # 使用utils.parse_opt()加载配置，参考predict.py
        self.config = utils.parse_opt()

        self.scorer = CustomerServiceQualityScorer(self.config)

    def test_score_calculation_workflow(self):
        """测试完整的评分计算流程"""
        # 模拟情感概率
        emotion_probabilities = np.array([0.1, 0.5, 0.3, 0.05, 0.05])

        # 计算情感得分
        emotion_scores = self.scorer.calculate_emotion_score(emotion_probabilities)

        # 计算质量评分
        quality_score = self.scorer.calculate_quality_score(emotion_scores)

        # 验证结果
        self.assertIsNotNone(quality_score)
        self.assertGreater(quality_score.overall_score, 0)
        self.assertLessEqual(quality_score.overall_score, 100)

        # 验证比例总和
        total_ratio = (
            quality_score.positive_ratio +
            quality_score.negative_ratio +
            quality_score.neutral_ratio
        )
        self.assertAlmostEqual(total_ratio, 1.0, places=4)

    def test_report_generation_workflow(self):
        """测试报告生成流程"""
        emotion_probabilities = np.array([0.05, 0.6, 0.25, 0.05, 0.05])

        emotion_scores = self.scorer.calculate_emotion_score(emotion_probabilities)
        quality_score = self.scorer.calculate_quality_score(emotion_scores)
        report = self.scorer.generate_score_report(quality_score, "test.wav")

        # 验证报告完整性
        self.assertIsInstance(report, str)
        self.assertGreater(len(report), 100)

        # 验证关键信息
        self.assertIn("test.wav", report)
        self.assertIn("客服质量得分", report)


class TestRealAudio(unittest.TestCase):
    """真实音频测试（参考predict.py的实际使用）"""

    def setUp(self):
        """测试用例初始化"""
        # 使用utils.parse_opt()加载配置，参考predict.py
        self.config = utils.parse_opt()

        # 创建scorer
        try:
            self.scorer = CustomerServiceQualityScorer(self.config)
        except Exception as e:
            print(f"警告: 无法加载模型 ({str(e)})，跳过真实音频测试")
            self.scorer = None

    def test_real_audio_scoring(self):
        """测试真实音频文件评分（如果模型可用）"""
        if self.scorer is None or self.scorer.model is None:
            self.skipTest("模型未加载，跳过真实音频测试")

        # 测试音频文件路径（参考predict.py）
        test_audio = rf"D:\Desktop\客服_爱给网_aigei_com.mp3"

        if not os.path.exists(test_audio):
            self.skipTest(f"测试音频文件不存在: {test_audio}")

        # 对音频进行评分
        try:
            quality_score = self.scorer.score_audio(test_audio, save_report=False)

            # 验证结果
            self.assertIsNotNone(quality_score)
            self.assertGreater(quality_score.overall_score, 0)
            self.assertLessEqual(quality_score.overall_score, 100)

            # 验证比例总和
            total_ratio = (
                quality_score.positive_ratio +
                quality_score.negative_ratio +
                quality_score.neutral_ratio
            )
            self.assertAlmostEqual(total_ratio, 1.0, places=4)

        except Exception as e:
            self.fail(f"真实音频评分失败: {str(e)}")


def run_tests():
    """运行所有测试"""
    # 创建测试套件
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # 添加所有测试类
    suite.addTests(loader.loadTestsFromTestCase(TestEmotionScore))
    suite.addTests(loader.loadTestsFromTestCase(TestQualityScore))
    suite.addTests(loader.loadTestsFromTestCase(TestCustomerServiceQualityScorer))
    suite.addTests(loader.loadTestsFromTestCase(TestEdgeCases))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegration))
    suite.addTests(loader.loadTestsFromTestCase(TestRealAudio))

    # 运行测试
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # 输出测试结果
    print("\n" + "=" * 80)
    print("测试结果汇总")
    print("=" * 80)
    print(f"运行测试: {result.testsRun}")
    print(f"成功: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"失败: {len(result.failures)}")
    print(f"错误: {len(result.errors)}")
    print("=" * 80)

    return result


if __name__ == '__main__':
    print("=" * 80)
    print("智能客服质量打分系统 - 测试套件")
    print("=" * 80)
    print("基于predict.py模板设计")
    print()

    result = run_tests()

    # 如果有失败或错误，返回非零退出码
    if not result.wasSuccessful():
        exit(1)
