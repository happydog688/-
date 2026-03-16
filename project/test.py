import numpy as np
import torch
import matplotlib.pyplot as plt
import os
import argparse
from loader import CMAPSSDataLoader
from model import ContinualLearningModel
import pandas as pd
from tabulate import tabulate

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def main():
    # 添加命令行参数
    parser = argparse.ArgumentParser(description='CMAPSS持续学习模型测试')
    parser.add_argument('--model-path', type=str, default='e:\\project\\models', help='模型保存路径')
    parser.add_argument('--task', type=int, default=4, help='指定要测试的任务ID (1-4)，默认测试任务4')
    parser.add_argument('--batch-size', type=int, default=64, help='批次大小')
    parser.add_argument('--save-dir', type=str, default='e:\\project\\test_results', help='测试结果保存路径')
    args = parser.parse_args()
    
    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)
    
    # 设置随机种子以确保可重复性
    np.random.seed(42)
    torch.manual_seed(42)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 初始化数据加载器
    data_loader = CMAPSSDataLoader()
    
    # 选择特征列
    feature_columns = ['setting1', 'setting2', 'setting3'] + \
                     [f's{i}' for i in range(1, 22)]
    
    # 加载第一个任务的数据以获取实际特征数量
    train_df, test_df, _ = data_loader.load_dataset(1, visualize=False, filter_zero_variance=True)
    
    # 预处理
    X_sample, _, _, _ = data_loader.preprocess_data(
        train_df, test_df, sequence_length=30, feature_columns=feature_columns
    )
    
    # 实际输入维度
    input_dim = X_sample.shape[2]
    
    # 测试指定任务的模型
    test_final_model(args.task, args.model_path, data_loader, device, input_dim, feature_columns, args.batch_size, args.save_dir)

def test_final_model(task_id, model_path, data_loader, device, input_dim, feature_columns, batch_size, save_dir):
    """测试最终任务的模型性能"""
    print(f"\n=== 测试任务 {task_id} 的模型性能 ===")
    
    # 加载模型
    model_file = os.path.join(model_path, f'Task_{task_id}_model.pth')
    if not os.path.exists(model_file):
        print(f"错误: 模型文件 {model_file} 不存在!")
        return
    
    model = ContinualLearningModel(input_dim, device)
    model.load_model(model_file)
    print(f"已加载模型: {model_file}")
    
    # 测试所有任务
    results = {}
    for eval_task_id in range(1, 5):
        print(f"\n评估任务 {eval_task_id}...")
        
        # 加载评估数据
        eval_train_df, eval_test_df, eval_rul_df = data_loader.load_dataset(eval_task_id)
        
        # 预处理评估数据
        _, _, eval_X_test, unit_numbers_test = data_loader.preprocess_data(
            eval_train_df, eval_test_df, sequence_length=30, feature_columns=feature_columns, task_id=eval_task_id
        )
        
        # 预测RUL
        predicted_rul = model.predict(eval_X_test, task_id=eval_task_id)
        
        # 获取真实RUL
        true_rul = eval_rul_df['RUL'].values
        
        # 如果unit_numbers_test不是顺序0~99，需要按unit_numbers_test顺序取RUL
        if not np.all(unit_numbers_test == np.arange(len(true_rul)) + 1):
            id_order = eval_test_df['id'].unique()
            id_to_rul = dict(zip(id_order, true_rul))
            true_rul = np.array([id_to_rul[uid] for uid in unit_numbers_test])
        
        # 评估结果
        evaluation = model.evaluate_rul_predictions(true_rul, predicted_rul)
        print(f"任务 {eval_task_id} 评估结果 - RMSE: {evaluation['rmse']:.4f}, Score: {evaluation['score']:.4f}")
        
        results[eval_task_id] = evaluation
        
        # 可视化结果
        visualize_results(true_rul, predicted_rul, f"Model_{task_id}_Test_{eval_task_id}", save_dir)
    
    # 生成性能报告
    generate_performance_report(results, task_id, save_dir)

def visualize_results(true_rul, predicted_rul, title_suffix, save_dir):
    """可视化预测结果"""
    plt.figure(figsize=(10, 6))
    plt.plot(true_rul, 'b-', label='真实RUL')
    plt.plot(predicted_rul, 'r-', label='预测RUL')
    plt.title(f'RUL预测结果 - {title_suffix}')
    plt.xlabel('发动机ID')
    plt.ylabel('RUL')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, f'rul_prediction_{title_suffix}.png'))
    plt.close()
    
    # 计算误差
    errors = predicted_rul - true_rul
    
    # 添加误差子图
    plt.figure(figsize=(10, 6))
    plt.bar(range(len(errors)), errors)
    plt.axhline(y=0, color='r', linestyle='--')
    plt.title(f'预测误差 - {title_suffix}')
    plt.xlabel('发动机ID')
    plt.ylabel('误差 (预测 - 真实)')
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, f'error_{title_suffix}.png'))
    plt.close()
    
    # 绘制散点图
    plt.figure(figsize=(8, 8))
    plt.scatter(true_rul, predicted_rul, alpha=0.6)
    
    # 添加对角线
    max_val = max(np.max(true_rul), np.max(predicted_rul))
    min_val = min(np.min(true_rul), np.min(predicted_rul))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--')
    
    plt.title(f'真实值 vs 预测值 - {title_suffix}')
    plt.xlabel('真实RUL')
    plt.ylabel('预测RUL')
    plt.grid(True)
    plt.axis('equal')
    plt.savefig(os.path.join(save_dir, f'scatter_{title_suffix}.png'))
    plt.close()

def generate_performance_report(results, model_task_id, save_dir):
    """生成单个模型的性能报告"""
    print("\n=== 性能报告 ===")
    
    # 创建表格数据
    table_data = []
    for task_id, metrics in results.items():
        table_data.append([
            task_id,
            f"{metrics['rmse']:.4f}",
            f"{metrics['score']:.4f}"
        ])
    
    # 打印表格
    headers = ["任务ID", "RMSE", "Score"]
    print(tabulate(table_data, headers=headers, tablefmt="grid"))
    
    # 保存报告到文件
    with open(os.path.join(save_dir, f'model_{model_task_id}_report.txt'), 'w', encoding='utf-8') as f:
        f.write(f"模型 {model_task_id} 性能报告\n")
        f.write("=" * 40 + "\n\n")
        f.write(tabulate(table_data, headers=headers, tablefmt="grid"))
        f.write("\n\n")
        
        # 添加平均性能
        avg_rmse = np.mean([results[task_id]['rmse'] for task_id in results])
        avg_score = np.mean([results[task_id]['score'] for task_id in results])
        f.write(f"平均 RMSE: {avg_rmse:.4f}\n")
        f.write(f"平均 Score: {avg_score:.4f}\n")

if __name__ == "__main__":
    main()