CMAPSS 发动机剩余寿命预测系统文档
系统概述
  本系统是一个基于深度学习的发动机剩余使用寿命（RUL）预测系统，使用NASA的CMAPSS（Commercial Modular Aero-Propulsion System Simulation）数据集进行训练和测试。系统采用持续学习（Continual Learning）方法，能够在学习新任务的同时保持对先前任务的记忆，有效减轻灾难性遗忘问题。

主要功能
1.数据加载与预处理
2.基于双向LSTM和多头注意力机制的RUL预测
3.持续学习训练流程
4.模型性能评估与可视化
5.灾难性遗忘分析

系统架构
系统由以下四个主要模块组成
数据加载模块 （loader.py）：负责加载和预处理CMAPSS数据集
模型模块 （model.py）：定义神经网络结构和持续学习模型
训练模块 （train.py）：实现模型训练和评估流程
测试模块 （test.py）：用于测试模型性能和分析灾难性遗忘