import numpy as np
import pandas as pd
import os
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

class CMAPSSDataLoader:
    def __init__(self, data_path='e:\\project3\\project\\CMAPSS'):
        self.data_path = data_path
        self.column_names = ['id', 'cycle', 'setting1', 'setting2', 'setting3', 
                             's1', 's2', 's3', 's4', 's5', 's6', 's7', 's8', 's9', 's10', 
                             's11', 's12', 's13', 's14', 's15', 's16', 's17', 's18', 's19', 's20', 's21']
        self.scaler = MinMaxScaler()
        # 任务RUL范围映射
        self.task_rul_ranges = {
            1: (0, 150),
            2: (0, 200),
            3: (0, 150),
            4: (0, 200)
        }
        self.rul_min = None
        self.rul_max = None
    
    def load_dataset(self, dataset_id=1, visualize=False, filter_zero_variance=False):
        """
        加载指定的CMAPSS数据集
        
        参数:
            dataset_id: 数据集ID (1-4)，对应FD001-FD004
            visualize: 是否可视化数据
            filter_zero_variance: 是否过滤零方差特征
        
        返回:
            训练数据、测试数据和RUL值
        """
        train_file = os.path.join(self.data_path, f'train_FD00{dataset_id}.txt')
        test_file = os.path.join(self.data_path, f'test_FD00{dataset_id}.txt')
        rul_file = os.path.join(self.data_path, f'RUL_FD00{dataset_id}.txt')
        
        # 加载训练数据
        train_df = pd.read_csv(train_file, sep=' ', header=None)
        train_df.drop(train_df.columns[[26, 27]], axis=1, inplace=True)
        train_df.columns = self.column_names
        train_df = train_df.sort_values(['id', 'cycle'])
        
        # 加载测试数据
        test_df = pd.read_csv(test_file, sep=' ', header=None)
        test_df.drop(test_df.columns[[26, 27]], axis=1, inplace=True)
        test_df.columns = self.column_names
        test_df = test_df.sort_values(['id', 'cycle'])
        
        # 加载RUL值
        rul_df = pd.read_csv(rul_file, sep=' ', header=None)
        # 删除最后一列（如果是空列）
        if rul_df.shape[1] > 1:
            rul_df.drop(rul_df.columns[-1], axis=1, inplace=True)

        rul_df.columns = ['RUL']
        
        # 数据清洗和异常值处理
        train_df = self._clean_data(train_df)
        test_df = self._clean_data(test_df)
        
        # 可视化数据
        if visualize:
            self.visualize_data(train_df, dataset_id)
        
        return train_df, test_df, rul_df
    
    def _clean_data(self, df):
        """清洗数据并处理异常值（3σ原则）、空值和0值"""
        df_clean = df.copy()
        sensor_columns = [f's{i}' for i in range(1, 22)]
        
        # 处理空值
        df_clean = df_clean.ffill()
        df_clean = df_clean.bfill()
        
        for col in sensor_columns:
            df_clean[col] = df_clean[col].astype(float)
            
            # 处理0值
            min_nonzero = df_clean.loc[df_clean[col] > 0, col].min()
            if not np.isnan(min_nonzero):
                df_clean.loc[df_clean[col] == 0, col] = min_nonzero * 0.5
            
            # 3σ异常值处理
            mean = df_clean[col].mean()
            std = df_clean[col].std()
            lower_bound = mean - 3 * std
            upper_bound = mean + 3 * std
            df_clean.loc[df_clean[col] < lower_bound, col] = lower_bound
            df_clean.loc[df_clean[col] > upper_bound, col] = upper_bound
        
        return df_clean
    
    def visualize_data(self, df, dataset_id):
        """可视化数据集中的传感器数据"""
        save_dir = 'e:\\project3\\project\\results'
        os.makedirs(save_dir, exist_ok=True)
        main_fig_path = os.path.join(save_dir, f'dataset_{dataset_id}_visualization.png')
        var_fig_path = os.path.join(save_dir, f'dataset_{dataset_id}_variances.png')

        if os.path.exists(main_fig_path) and os.path.exists(var_fig_path):
            print(f"数据集 FD00{dataset_id} 可视化已存在，跳过生成。")
            return
        
        # 获取所有传感器和设置列
        sensor_columns = [f's{i}' for i in range(1, 22)]
        setting_columns = ['setting1', 'setting2', 'setting3']
        feature_columns = setting_columns + sensor_columns
        
        # 创建子图
        n_cols = 4
        n_rows = (len(feature_columns) + n_cols - 1) // n_cols
        fig, ax = plt.subplots(nrows=n_rows, ncols=n_cols, figsize=(24, 20))
        ax = ax.ravel()
        
        # 绘制每个特征的曲线
        for i, feature in enumerate(feature_columns):
            df.groupby('id').plot(kind='line', x='cycle', y=feature, ax=ax[i])
            ax[i].set_title(feature)
            ax[i].get_legend().remove()
        
        plt.subplots_adjust(top=0.95, bottom=0.05, hspace=0.4, wspace=0.3)
        plt.suptitle(f'数据集 FD00{dataset_id} 传感器数据可视化', fontsize=16)
        plt.savefig(main_fig_path)
        plt.close()
        
        # 计算并显示方差
        variances = df[feature_columns].var()
        plt.figure(figsize=(12, 6))
        variances.sort_values().plot(kind='bar')
        plt.title(f'数据集 FD00{dataset_id} 特征方差')
        plt.ylabel('方差')
        plt.tight_layout()
        plt.savefig(var_fig_path)
        plt.close()
        
        print(f"数据集 FD00{dataset_id} 可视化完成，图表已保存到 {save_dir}")

    def preprocess_data(self, train_df, test_df, sequence_length=50, feature_columns=None, task_id=1):
        """
        精简版预处理：只做特征归一化和序列生成，不对RUL进行归一化
        """
        # 计算训练数据的RUL
        train_df = self._add_rul_column(train_df)
        
        # 限制RUL的值
        max_rul = self.task_rul_ranges.get(task_id, (0, 200))[1]
        train_df['RUL'] = train_df['RUL'].clip(upper=max_rul)
    
        # 使用全集特征
        if hasattr(self, 'filtered_features') and self.filtered_features:
            available_features = self.filtered_features
        elif feature_columns is not None:
            # 只保留存在于两者的特征，并确保不包含id和cycle
            available_features = [col for col in feature_columns 
                                if col in train_df.columns and col in test_df.columns
                                and col not in ['id', 'cycle']]
        else:
            # 默认使用所有传感器和设置列
            available_features = ['setting1', 'setting2', 'setting3'] + [f's{i}' for i in range(1, 22)]
            available_features = [col for col in available_features 
                                if col in train_df.columns and col in test_df.columns]
        
        # 特征归一化
        train_features = train_df[available_features].values
        self.scaler.fit(train_features)
        train_df[available_features] = self.scaler.transform(train_features)
        test_df[available_features] = self.scaler.transform(test_df[available_features].values)
    
        # 生成序列样本
        X_train, y_train = self._create_sequences(train_df, sequence_length, available_features)
        
        y_train = y_train.astype(np.float32)
        X_test, unit_numbers_test = self._create_test_sequences(test_df, sequence_length, available_features)
    
        return X_train, y_train, X_test, unit_numbers_test
    
    def _add_rul_column(self, df):
        """为训练数据添加RUL列"""
        # 按单元分组并计算每个单元的最大周期
        max_cycles = df.groupby('id')['cycle'].max().reset_index()
        max_cycles.columns = ['id', 'max_cycles']
        
        # 合并回原始数据
        df = df.merge(max_cycles, on='id', how='left')
        
        # 计算RUL
        df['RUL'] = df['max_cycles'] - df['cycle']
        
        df.drop('max_cycles', axis=1, inplace=True)
        
        return df
    
    def _create_sequences(self, df, sequence_length, feature_columns):
        """为训练数据创建序列样本"""
        X = []
        y = []
        
        # 按单元分组
        grouped = df.groupby('id')
        
        for _, group in grouped:
            if len(group) < sequence_length:
                continue
                
            # 创建序列
            for i in range(len(group) - sequence_length + 1):
                X.append(group[feature_columns].values[i:i+sequence_length])
                y.append(group['RUL'].values[i+sequence_length-1])
        
        return np.array(X), np.array(y)
    
    def _create_test_sequences(self, df, sequence_length, feature_columns):
        """为测试数据创建序列样本"""
        X = []
        unit_numbers = []
        
        # 按单元分组
        grouped = df.groupby('id')
        
        for unit, group in grouped:
            if len(group) < sequence_length:
                # 如果序列长度不够，使用填充
                pad_length = sequence_length - len(group)
                padded_data = np.pad(group[feature_columns].values, 
                                    ((pad_length, 0), (0, 0)), 
                                    'constant', constant_values=0)
                X.append(padded_data)
            else:
                X.append(group[feature_columns].values[-sequence_length:])
            
            unit_numbers.append(unit)
        
        return np.array(X), np.array(unit_numbers)
    