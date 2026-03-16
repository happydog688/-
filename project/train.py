import numpy as np
import torch
import matplotlib.pyplot as plt
from loader import CMAPSSDataLoader
from model import ContinualLearningModel
import os
import argparse

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def main():
    # 添加命令行参数
    parser = argparse.ArgumentParser(description='CMAPSS持续学习训练')
    parser.add_argument('--epochs', type=int, default=32, help='每个任务的训练轮数')
    parser.add_argument('--batch-size', type=int, default=64, help='批次大小')
    parser.add_argument('--save-dir', type=str, default='e:\\project3\\project\\results', help='结果保存路径')
    args = parser.parse_args()
    
    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)
    
    # 设置随机种子以确保可重复性
    np.random.seed(42)
    torch.manual_seed(42)
    
    # 初始化数据加载器
    data_loader = CMAPSSDataLoader()
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 持续学习实验
    run_continual_learning_experiment(data_loader, device, args)

def run_continual_learning_experiment(data_loader, device, args):
    """运行持续学习实验"""
    # 定义任务序列 (数据集ID)
    tasks = [1, 2, 3, 4]
    
    # 存储每个任务的评估结果
    results = {}
    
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
    
    # 初始化模型
    model = ContinualLearningModel(input_dim, device)
    
    # 创建模型保存目录
    models_dir = os.path.join(args.save_dir, 'models')
    os.makedirs(models_dir, exist_ok=True)
    
    for task_id in tasks:
        print(f"\n=== 学习任务 {task_id} (数据集 FD00{task_id}) ===")
        
        # 加载数据
        train_df, test_df, rul_df = data_loader.load_dataset(task_id, visualize=True, filter_zero_variance=True)
        
        # 预处理数据
        X_train, y_train, X_test, unit_numbers_test = data_loader.preprocess_data(
            train_df, test_df, sequence_length=30, feature_columns=feature_columns, task_id=task_id
        )
            
        print(f"训练样本数: {len(X_train)}, 测试样本数: {len(X_test)}")
        print(f"特征维度: {X_train.shape[2]}")
        
        # 多工况任务增加训练轮数
        task_epochs = args.epochs
        if task_id in [2, 4]:
            task_epochs = args.epochs * 2
            print(f"多工况任务 {task_id}，增加训练轮数至 {task_epochs}")
        
        # 训练模型
        print("开始训练模型...")
        train_losses, val_metrics = model.train(
            X_train, y_train, batch_size=args.batch_size, epochs=task_epochs, 
            task_id=task_id, multi_condition=(task_id in [2, 4])
        )
        
        # 绘制训练曲线
        plot_training_curves(train_losses, val_metrics, task_id, args.save_dir)
        
        # 评估所有已学习的任务
        task_results = {}
        for eval_task_id in range(1, task_id + 1):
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
            
            # 打印预测值和真实值的范围，用于调试
            print(f"预测RUL范围: {np.min(predicted_rul):.4f} - {np.max(predicted_rul):.4f}")
            print(f"真实RUL范围: {np.min(true_rul):.4f} - {np.max(true_rul):.4f}")
            
            # 如果unit_numbers_test不是顺序0~99，需要按unit_numbers_test顺序取RUL
            if not np.all(unit_numbers_test == np.arange(len(true_rul)) + 1):
                id_order = eval_test_df['id'].unique()
                id_to_rul = dict(zip(id_order, true_rul))
                true_rul = np.array([id_to_rul[uid] for uid in unit_numbers_test])
            
            # 评估结果
            evaluation = model.evaluate_rul_predictions(true_rul, predicted_rul)
            print(f"任务 {eval_task_id} 评估结果 - RMSE: {evaluation['rmse']:.4f}, Score: {evaluation['score']:.4f}")
            
            task_results[eval_task_id] = evaluation
            
            # 可视化结果
            visualize_results(true_rul, predicted_rul, f"Task_{task_id}_Eval_{eval_task_id}", args.save_dir)
        
        # 保存模型到文件
        model_file_path = os.path.join(models_dir, f'Task_{task_id}_model.pth')
        model.save_model(model_file_path)
        print(f"模型已保存到: {model_file_path}")
        
        results[task_id] = task_results

    # 分析遗忘
    analyze_forgetting(results, args.save_dir)

def visualize_results(true_rul, predicted_rul, title_suffix, save_dir):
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

def analyze_forgetting(results, save_dir):
    """分析遗忘 - 使用百分比表示遗忘率"""
    
    tasks = list(results.keys())
    forgetting_data = {}
    forgetting_percent = {}
    
    for task_id in range(1, max(tasks) + 1):
        rmse_values = []
        for learning_stage in range(task_id, max(tasks) + 1):
            if learning_stage in results and task_id in results[learning_stage]:
                rmse_values.append(results[learning_stage][task_id]['rmse'])
        forgetting_data[task_id] = rmse_values
        
        # 计算遗忘率百分比
        if len(rmse_values) > 1:
            # 初始RMSE (学习任务后立即评估的性能)
            initial_rmse = rmse_values[0]
            # 计算每个阶段相对于初始性能的遗忘率
            percent_values = [(rmse - initial_rmse) / initial_rmse * 100 for rmse in rmse_values]
            forgetting_percent[task_id] = percent_values
    
    # 可视化遗忘率百分比曲线
    plt.figure(figsize=(10, 6))
    for task_id, percent_values in forgetting_percent.items():
        if len(percent_values) > 1:
            plt.plot(range(task_id, task_id + len(percent_values)), percent_values, 
                    marker='o', label=f'任务 {task_id}')
    
    plt.title('灾难性遗忘分析 (遗忘率%)')
    plt.xlabel('学习阶段')
    plt.ylabel('遗忘率 (%)')
    plt.axhline(y=0, color='r', linestyle='--', alpha=0.3)  # 添加0%参考线
    plt.legend()
    plt.grid(True)
    
    # 保存遗忘率百分比图像
    plt.savefig(os.path.join(save_dir, 'forgetting_analysis_percent.png'))
    plt.close()
    
    # 打印遗忘率统计
    print("\n=== 遗忘率统计 ===")
    for task_id, percent_values in forgetting_percent.items():
        if len(percent_values) > 1:
            final_forgetting = percent_values[-1]
            print(f"任务 {task_id}: 最终遗忘率 = {final_forgetting:.2f}%")
            
            if final_forgetting > 0:
                print(f"  - 性能下降 {abs(final_forgetting):.2f}%")
            elif final_forgetting < 0:
                print(f"  - 性能提升 {abs(final_forgetting):.2f}%")
            else:
                print("  - 性能保持不变")

def plot_training_curves(train_losses, val_metrics, task_id, save_dir):
    """绘制训练过程的损失和验证指标曲线"""
    epochs = range(1, len(train_losses) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # 绘制训练损失曲线
    ax1.plot(epochs, train_losses, 'b-o', label='训练损失')
    ax1.set_title(f'任务 {task_id} 训练损失曲线')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('损失值')
    ax1.grid(True)
    ax1.legend()
    
    # 绘制验证RMSE曲线
    ax2.plot(epochs, [m['rmse'] for m in val_metrics], 'r-o', label='验证RMSE')
    ax2_twin = ax2.twinx()  # 创建共享x轴的第二个y轴
    ax2_twin.plot(epochs, [m['score'] for m in val_metrics], 'g-o', label='验证Score')
    ax2.set_title(f'任务 {task_id} 验证指标曲线')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('RMSE', color='r')
    ax2_twin.set_ylabel('Score', color='g')
    ax2.grid(True)
    
    # 合并两个y轴的图例
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
    
    plt.tight_layout()
    
    # 保存图表
    plt.savefig(os.path.join(save_dir, f'training_curves_task_{task_id}.png'))
    plt.close()

if __name__ == "__main__":
    main()