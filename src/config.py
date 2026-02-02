from dataclasses import dataclass
import argparse
from typing import Optional

@dataclass
class Config:
    """ICR Probe 训练配置类。"""
    
    # 模型参数
    input_dim: int = 32  # 输入维度
    hidden_dim: int = 128  # 隐藏层维度
    halu_threshold: float = 0.5  # 幻觉判定的阈值
    
    # 训练参数
    batch_size: int = 16  # 批次大小
    num_epochs: int = 100  # 训练轮数
    learning_rate: float = 1e-3  # 学习率
    weight_decay: float = 1e-5  # 权重衰减
    
    # 学习率调度参数
    lr_factor: float = 0.5  # 学习率调整因子
    lr_patience: int = 5  # 学习率调整耐心值（多少个epoch不提升则降低学习率）
    
    # 数据参数
    test_size: float = 0.2  # 测试集比例
    dataset_weight: bool = True  # 是否使用数据集权重
    
    # 路径参数
    data_dir: str = None  # 数据目录
    save_dir: str = None  # 保存目录
    
    @classmethod
    def from_args(cls):
        """从命令行参数创建配置对象。"""
        parser = argparse.ArgumentParser()
        # 添加参数
        parser.add_argument('--data_dir', required=True, help='数据文件路径')
        parser.add_argument('--save_dir', required=True, help='模型保存路径')
        parser.add_argument('--halu_threshold', type=float, default=0.5, help='幻觉判定阈值')
        
        args = parser.parse_args()
        return cls(**vars(args))
