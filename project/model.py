import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

class CMAPSSDataset(Dataset):
    def __init__(self, X, y=None):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y) if y is not None else None
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        if self.y is not None:
            return self.X[idx], self.y[idx]
        return self.X[idx]

# 双向LSTM模型
class BDLSTM(nn.Module):
    def __init__(self, input_dim=24, hidden_size=64, seq_length=30, dropout_rate=0.2, num_layers=2, n_heads=4):
        super(BDLSTM, self).__init__()
        self.seq_length = seq_length
        self.hidden_size = hidden_size
        self.n_heads = n_heads
        
        # LSTM层
        self.lstm = nn.LSTM(
            batch_first=True, 
            input_size=input_dim, 
            hidden_size=hidden_size, 
            num_layers=num_layers,
            bidirectional=True,
            dropout=dropout_rate if num_layers > 1 else 0
        )
        
        # 多头注意力层
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=hidden_size*2,  # 双向LSTM的输出维度是hidden_size*2
            num_heads=n_heads,
            dropout=dropout_rate,
            batch_first=True
        )
        
        # 层归一化
        self.layer_norm = nn.LayerNorm(hidden_size*2)
        
        # 统计特征提取
        self.stats_net = nn.Sequential(
            nn.Linear(in_features=input_dim*2, out_features=32),
            nn.LeakyReLU(0.1),
            nn.BatchNorm1d(32),
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features=32, out_features=16),
            nn.LeakyReLU(0.1)
        )
        
        # 序列特征提取
        self.seq_net = nn.Sequential(
            nn.Linear(in_features=seq_length*hidden_size*2, out_features=64),
            nn.LeakyReLU(0.1),
            nn.BatchNorm1d(64),
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features=64, out_features=32),
            nn.LeakyReLU(0.1),
            nn.BatchNorm1d(32),
            nn.Linear(in_features=32, out_features=16),
            nn.LeakyReLU(0.1)
        )
        
        # 输出层
        self.combined = nn.Sequential(
            nn.Linear(in_features=32, out_features=32),
            nn.LeakyReLU(0.1),
            nn.Dropout(p=dropout_rate/2),
            nn.Linear(in_features=32, out_features=16),
            nn.LeakyReLU(0.1),
            nn.Linear(in_features=16, out_features=1),
        )
        
        self._initialize_weights()
        
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, inputs):  # batch_size, seq_length, input_dim
        # 统计特征
        mean = torch.mean(inputs, dim=1)
        std = torch.std(inputs, dim=1)
        stats_features = torch.cat((mean, std), dim=1)
        y = self.stats_net(stats_features)
        
        # 序列特征 - LSTM
        lstm_out, _ = self.lstm(inputs)  # [batch_size, seq_length, hidden_size*2]

        # 应用多头注意力
        attn_output, _ = self.multihead_attn(
            query=lstm_out,
            key=lstm_out,
            value=lstm_out
        )
        
        # 残差连接和层归一化
        attn_output = self.layer_norm(lstm_out + attn_output)
        
        # 展平并通过序列特征网络
        x = attn_output.reshape(-1, self.seq_length*self.hidden_size*2)
        x = self.seq_net(x)
        
        # 合并特征并输出
        combined = torch.cat((x, y), dim=1)
        return self.combined(combined).squeeze(-1)

# 持续学习模型
class ContinualLearningModel:
    def __init__(self, input_dim, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.input_dim = input_dim
        self.model = BDLSTM(
            input_dim=input_dim, 
            hidden_size=64, 
            seq_length=30,
            n_heads=8  # 添加多头注意力参数
        ).to(device)
        
        # 持续学习参数
        self.memory_buffer = {}
        self.ewc_data = {}
        self.memory_size_per_task = 5000
        self.memory_strategy = 'random'
        self.ewc_lambda = 1.0
        
        # 任务特定参数
        self.task_rul_ranges = {
            1: (0, 150),
            2: (0, 200),
            3: (0, 150),
            4: (0, 200)
        }
        
        # 记录性能
        self.initial_performance = {}
    
    # 修改 model.py 中的损失函数
    def loss_fn(self, pred, target, task_id=None):
        # 基础MSE损失
        mse_loss = F.mse_loss(pred, target)
        
        # 添加方向性惩罚
        diff = pred - target
        direction_penalty = torch.zeros_like(diff).to(self.device)
        late_pred_mask = diff > 0
        early_pred_mask = diff <= 0
        
        # 对于多工况任务，调整方向性惩罚权重，更严重惩罚预测偏低的情况
        if task_id in [2, 4]:
            direction_penalty[late_pred_mask] = 1.5 * torch.abs(diff[late_pred_mask])
            direction_penalty[early_pred_mask] = 3.0 * torch.abs(diff[early_pred_mask])  # 增加对预测偏低的惩罚
        else:
            direction_penalty[late_pred_mask] = 2.0 * torch.abs(diff[late_pred_mask])
            direction_penalty[early_pred_mask] = 0.5 * torch.abs(diff[early_pred_mask])
            
        asymmetric_loss = torch.mean(direction_penalty)
        
        # 添加针对高RUL值的特殊处理
        if task_id in [2, 4]:
            # 计算高RUL值的掩码（原始值大于120的样本）
            high_rul_mask = target > 120
            
            if torch.any(high_rul_mask):
                # 对高RUL值样本的MSE损失增加权重
                high_rul_mse = F.mse_loss(
                    pred[high_rul_mask], 
                    target[high_rul_mask], 
                    reduction='none'
                )
                # 对预测偏低的高RUL样本增加额外惩罚
                high_rul_penalty = torch.zeros_like(high_rul_mse).to(self.device)
                high_rul_under_pred = pred[high_rul_mask] < target[high_rul_mask]
                high_rul_penalty[high_rul_under_pred] = 2.0 * high_rul_mse[high_rul_under_pred]
                
                # 将高RUL特殊损失添加到总损失中
                high_rul_loss = torch.mean(high_rul_mse + high_rul_penalty)
                return 0.5 * mse_loss + 0.3 * asymmetric_loss + 0.2 * high_rul_loss
            
            # 多工况任务使用修改后的损失组合
            return 0.5 * mse_loss + 0.5 * asymmetric_loss
        
        # 单工况任务使用原始损失组合
        return 0.7 * mse_loss + 0.3 * asymmetric_loss
    
    def estimate_fisher(self, data_loader, task_id):
        fisher = {n: torch.zeros_like(p) for n, p in self.model.named_parameters() if p.requires_grad}
        self.model.train()
        n_samples = 0
        
        for X_batch, y_batch in data_loader:
            n_samples += X_batch.size(0)
            X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
            
            self.model.zero_grad()
            outputs = self.model(X_batch)
            loss = self.loss_fn(outputs, y_batch)
            loss.backward()
            
            for n, p in self.model.named_parameters():
                if p.grad is not None:
                    fisher[n] += p.grad.data.pow(2)
            
            if n_samples >= 1000:
                break
        
        for n in fisher:
            fisher[n] = fisher[n] / n_samples
        
        return fisher
    
    def train(self, X_train, y_train, batch_size=64, epochs=40, task_id=None, validation_split=0.1,learning_rate=5e-4, multi_condition=False):
        self.model.train()
        
        # 记录训练过程
        train_losses = []
        val_metrics = []
        
        # 数据分割
        indices = np.random.permutation(len(X_train))
        val_size = int(validation_split * len(X_train))
        train_indices, val_indices = indices[:-val_size], indices[-val_size:]
        
        X_train_split, y_train_split = X_train[train_indices], y_train[train_indices]
        X_val, y_val = X_train[val_indices], y_train[val_indices]
        
        # 记忆回放
        if task_id is not None:
            memory_indices = np.random.choice(
                len(X_train_split), 
                min(self.memory_size_per_task, len(X_train_split)), 
                replace=False
            )
            self.memory_buffer[task_id] = (
                X_train_split[memory_indices].copy(), 
                y_train_split[memory_indices].copy()
            )
        
        # 准备训练数据
        replay_X, replay_y = self._prepare_replay_data(task_id)
        if replay_X is not None:
            X_train_combined = np.vstack((X_train_split, replay_X))
            y_train_combined = np.concatenate((y_train_split, replay_y))
            combined_indices = np.random.permutation(len(X_train_combined))
            X_train_combined = X_train_combined[combined_indices]
            y_train_combined = y_train_combined[combined_indices]
        else:
            X_train_combined, y_train_combined = X_train_split, y_train_split
        
        # 创建数据加载器
        train_dataset = CMAPSSDataset(X_train_combined, y_train_combined)
        val_dataset = CMAPSSDataset(X_val, y_val)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size)
        
        # 优化器
        lr = learning_rate * 0.8 if multi_condition else learning_rate 
        weight_decay = 1e-5
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        
        # 学习率调度器
        if multi_condition:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='min', factor=0.8, patience=8
            )
        else:
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='min', factor=0.5, patience=5
            )
        
        # 训练循环
        best_val_metric = float('inf')
        best_model_state = None
        patience = 15 if task_id in [2, 4] else 10  # 增加多工况任务的耐心值
        patience_counter = 0
        
        for epoch in range(1, epochs + 1):
            self.model.train()
            epoch_losses = []
            
            for X_batch, y_batch in train_loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                
                self.optimizer.zero_grad()
                outputs = self.model(X_batch)
                
                # 计算损失
                loss = self.loss_fn(outputs, y_batch)
                
                # 添加EWC损失
                ewc_loss = 0
                for prev_task_id, (prev_params, fisher) in self.ewc_data.items():
                    for n, p in self.model.named_parameters():
                        if n in fisher and n in prev_params:
                            ewc_loss += (fisher[n] * (p - prev_params[n]).pow(2)).sum()
                
                if ewc_loss > 0:
                    loss += self.ewc_lambda * ewc_loss
                
                loss.backward()
                
                # 梯度裁剪，防止梯度爆炸
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                self.optimizer.step()
                epoch_losses.append(loss.item())
            
            # 验证
            val_metrics_epoch = self._validate(val_loader, task_id)
            train_loss = np.mean(epoch_losses)
            train_losses.append(train_loss)
            val_metrics.append(val_metrics_epoch)
            
            # 更新学习率
            scheduler.step(val_metrics_epoch['rmse'])
            
            # 打印训练信息
            print(f"Epoch {epoch}/{epochs}")
            print(f"Train Loss: {train_loss:.4f}")
            print(f"Validation => RMSE: {val_metrics_epoch['rmse']:.4f}, Score: {val_metrics_epoch['score']:.4f}")
            
            # 保存最佳模型
            if val_metrics_epoch['rmse'] < best_val_metric:
                best_val_metric = val_metrics_epoch['rmse']
                best_model_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                
            # 早停
            if patience_counter >= patience:
                print(f"早停: {patience} 个epoch没有改善")
                break
        
        # 恢复最佳模型
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
            for k, v in best_model_state.items():
                best_model_state[k] = v.to(self.device)
        
        # 更新EWC数据
        fisher_loader = DataLoader(CMAPSSDataset(X_train_split[:3000], y_train_split[:3000]), 
                                  batch_size=batch_size)
        fisher = self.estimate_fisher(fisher_loader, task_id)
        
        # 保存当前参数和Fisher信息
        self.ewc_data[task_id] = (
            {n: p.clone().detach() for n, p in self.model.named_parameters() if p.requires_grad},
            fisher
        )
        
        return train_losses, val_metrics
    
    def _validate(self, val_loader, task_id=None):
        """验证模型性能"""
        self.model.eval()
        predictions = []
        targets = []
        
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                outputs = self.model(X_batch)
                predictions.append(outputs.cpu().numpy())
                targets.append(y_batch.cpu().numpy())
        
        predictions = np.concatenate(predictions)
        targets = np.concatenate(targets)
        
        # 移除反归一化处理，直接使用模型输出的RUL值
        
        # 计算评估指标
        evaluation = self.evaluate_rul_predictions(targets, predictions)
        
        return evaluation

    def predict(self, X_test, task_id=None):
        self.model.eval()
        
        test_dataset = CMAPSSDataset(X_test)
        test_loader = DataLoader(test_dataset, batch_size=64)
        
        predictions = []
        with torch.no_grad():
            for X_batch in test_loader:
                X_batch = X_batch.to(self.device)
                outputs = self.model(X_batch)
                predictions.append(outputs.cpu().numpy())
        
        predictions = np.concatenate(predictions)
        
        return predictions
    
    def calculate_score(self, predicted, actual):
        score = 0
        if isinstance(actual, torch.Tensor):
            actual = actual.cpu().numpy()
        if isinstance(predicted, torch.Tensor):
            predicted = predicted.cpu().numpy()
            
        for i in range(len(predicted)):
            if actual[i] <= predicted[i]:  # 晚预测
                score += np.exp(-(actual[i] - predicted[i]) / 10.0) - 1
            else:  # 早预测
                score += np.exp((actual[i] - predicted[i]) / 13.0) - 1
        return score
    
    def evaluate_rul_predictions(self, true_rul, predicted_rul):
        rmse = np.sqrt(np.mean((predicted_rul - true_rul) ** 2))
        score = self.calculate_score(predicted_rul, true_rul)
        return {'rmse': rmse, 'score': score}
    
    def save_model(self, filepath):
        save_dict = {
            'model': self.model.state_dict(),
            'ewc_data': self.ewc_data,
            'initial_performance': self.initial_performance
        }
        torch.save(save_dict, filepath)
    
    def load_model(self, filepath):
        saved_dict = torch.load(filepath)
        self.model.load_state_dict(saved_dict['model'])
        if 'ewc_data' in saved_dict:
            self.ewc_data = saved_dict['ewc_data']
        if 'initial_performance' in saved_dict:
            self.initial_performance = saved_dict['initial_performance']
    
    def _prepare_replay_data(self, current_task_id):
        if not self.memory_buffer or current_task_id is None or current_task_id <= 1:
            return None, None
            
        replay_X, replay_y = [], []
        for task_id in self.memory_buffer:
            if task_id < current_task_id:
                task_X, task_y = self.memory_buffer[task_id]
                max_samples = min(2000, len(task_X))
                
                if len(task_X) > max_samples:
                    indices = np.random.choice(len(task_X), max_samples, replace=False)
                    replay_X.append(task_X[indices])
                    replay_y.append(task_y[indices])
                else:
                    replay_X.append(task_X)
                    replay_y.append(task_y)
                    
        if not replay_X:
            return None, None
            
        return np.vstack(replay_X), np.concatenate(replay_y)