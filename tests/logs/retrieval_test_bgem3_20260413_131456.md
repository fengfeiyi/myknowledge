# 检索质量测试报告 (bge-m3 正式版)

**时间**: 2026-04-13 13:14:56
**模型**: BAAI/bge-m3 (本地)
**优化措施**:

- parser.py: 章节正则修复、References 噪声过滤、章节名规范化
- chunker.py: 每个 chunk 注入 `[论文标题 | 章节]` 上下文前缀
- config.py: chunk_size 512→384, overlap 50→80, Abstract 不切分
- indexer.py: 中文→英文 查询增强

## 详细结果

[Q1] ⚠️ Score=0.7308 | Hit=100% | KW=100% | YOLOv4相比YOLOv3有哪些改进？
[Q2] ⚠️ Score=0.7380 | Hit=100% | KW=100% | DETR如何用Transformer实现端到端目标检测？
[Q3] ✅ Score=0.8069 | Hit=100% | KW=80% | Focal Loss如何解决目标检测中的类别不平衡问题？
[Q4] ⚠️ Score=0.7510 | Hit=100% | KW=100% | FPN特征金字塔网络的结构和原理是什么？
[Q5] ⚠️ Score=0.7749 | Hit=100% | KW=60% | FCOS anchor-free检测方法的核心思想是什么？
======================================================================
📊 正式测试汇总 (bge-m3 + 查询增强 + 上下文注入)
======================================================================
  测试问题数:       5
  平均 Top-1 相似度: 0.7603   ⚠️ 未达标(<0.8)，差 0.0397
  平均命中率(Top-3): 100.0%
  平均关键词匹配率:  88.0%

  各题分数: [0.731, 0.738, 0.807, 0.751, 0.775]

======================================================================

**YOLOv4相比YOLOv3有哪些改进？**
     → 来源: YOLOv4- Optimal Speed and Accuracy of Object Detection.pdf | 章节: 3. Method
内容: `[YOLOv4 Optimal Speed and Accuracy of Object Detection | 3. Method] We modify SAM from spatial-wise attention to point- wise attention, and replace sh`...

**DETR如何用Transformer实现端到端目标检测？**
     → 来源: DEFORMABLE DETR- DEFORMABLE TRANSFORMERS FOR END-TO-END OBJECT DETECTION.pdf | 章节: Appendix A.3 for the details. In this way, the learned decoder attention will have strong correlation
内容: `[DEFORMABLE DETR DEFORMABLE TRANSFORMERS FOR END TO END OBJECT DETECTION | Appendix A.3 for the details. In this way, the learned decoder attention wi`...

**Focal Loss如何解决目标检测中的类别不平衡问题？**
     → 来源: Focal Loss for Dense Object Detection.pdf | 章节: 1. Introduction
内容: `[Focal Loss for Dense Object Detection | 1. Introduction] This inefﬁciency is a classic problem in object detection that is typically addressed via te`...

**FPN特征金字塔网络的结构和原理是什么？**
     → 来源: Feature Pyramid Networks for Object Detection.pdf | 章节: Abstract
内容: `[Feature Pyramid Networks for Object Detection | Abstract] Feature pyramids are a basic component in recognition systems for detecting objects at diff`...

**FCOS anchor-free检测方法的核心思想是什么？**
     → 来源: FCOS- Fully Convolutional One-Stage Object Detection.pdf | 章节: 1. Introduction
内容: `[FCOS Fully Convolutional One Stage Object Detection | 1. Introduction] In order to suppress these low-quality detections, we intro- duce a novel “cen`...
