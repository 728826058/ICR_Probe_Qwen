# -*- coding: utf-8 -*-
import os
import json
import logging
from typing import List, Dict, Union, Tuple
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, auc, roc_curve
from torch.optim.lr_scheduler import ReduceLROnPlateau

from .utils import ICRProbe


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ICRProbeTrainer:
    """ICR Probe 的训练器类。"""
    
    def __init__(self, model=None, train_loader=None, val_loader=None, config=None):
        if config is None:
            raise ValueError("必须提供 config 才能初始化 ICRProbeTrainer。")
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        
    def setup_data(self):
        """设置数据加载器。"""
        if self.train_loader is not None and self.val_loader is not None:
            return
        raise NotImplementedError(
            "setup_data 需要预构建的 train/val 加载器；请在实例化训练器时提供它们。"
        )
        
    def setup_model(self):
        """设置模型和优化组件。"""
        if self.train_loader is None:
            raise ValueError("在设置模型之前必须提供 train_loader。")
        input_dim = next(iter(self.train_loader))[0].shape[1]
        if self.model is None:
            self.model = ICRProbe(input_dim=input_dim)
        self.model = self.model.to(self.device)
        self.criterion = nn.BCELoss()
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), 
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay
        )
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=self.config.lr_factor,
            patience=self.config.lr_patience
        )

    def train(self):
        """训练模型。"""
        if self.model is None:
            raise ValueError("模型未初始化。请在 train() 之前调用 setup_model()。")
        best_val_loss = float('inf')
        for epoch in range(self.config.num_epochs):
            train_loss = self._train_epoch()
            val_metrics = self._validate_epoch()
            
            # 记录指标
            self._log_metrics(epoch, train_loss, val_metrics)
            
            # 保存最佳模型
            if val_metrics['val_loss'] < best_val_loss:
                best_val_loss = val_metrics['val_loss']
                self.save_model()
                
            self.scheduler.step(val_metrics['val_loss'])

    def save_model(self):
        """保存模型和配置。"""
        if not self.config.save_dir:
            raise ValueError("保存模型前必须设置 config.save_dir。")
        save_dir = Path(self.config.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存模型
        torch.save(self.model.state_dict(), save_dir / 'model.pth')
        
        # 保存配置
        with open(save_dir / 'config.json', 'w') as f:
            json.dump(self.config.__dict__, f, indent=4)

    def _train_epoch(self):
        """运行一个训练 epoch。"""
        self.model.train()
        total_loss = 0
        for X_batch, y_batch in self.train_loader:
            X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(X_batch)
            loss = self.criterion(outputs, y_batch.unsqueeze(1))
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            
        return total_loss / len(self.train_loader)

    def _validate_epoch(self):
        """运行验证并计算指标。"""
        self.model.eval()
        metrics = {}
        val_losses = []
        val_preds = []
        val_preds_continuous = []
        val_labels = []
        with torch.no_grad():
            for X_batch, y_batch in self.val_loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                outputs = self.model(X_batch)
                loss = self.criterion(outputs, y_batch.unsqueeze(1))
                val_losses.append(loss.item())
                outputs = outputs.squeeze()
                preds = outputs.round()
                preds_continuous = outputs
                val_preds.extend(preds.cpu().numpy().tolist())
                val_preds_continuous.extend(preds_continuous.cpu().numpy().tolist())
                val_labels.extend(y_batch.cpu().numpy().tolist())

        TP = FP = FN = TN = 0
        for i in range(len(val_preds_continuous)):
            if val_preds_continuous[i] >= self.config.halu_threshold:
                if val_labels[i] == 1:
                    TP += 1
                else:
                    FP += 1
            else:
                if val_labels[i] == 1:
                    FN += 1
                else:
                    TN += 1
        precision = TP / (TP + FP) if (TP + FP) > 0 else 0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0
        accuracy = (TP + TN) / (TP + TN + FP + FN) if (TP + TN + FP + FN) > 0 else 0
        mean_neg_pred = np.mean([val_preds_continuous[i] for i in range(len(val_preds_continuous)) if val_labels[i] == 0])
        mean_pos_pred = np.mean([val_preds_continuous[i] for i in range(len(val_preds_continuous)) if val_labels[i] == 1])
        f1 = f1_score(val_labels, val_preds)
        fpr, tpr, thresholds = roc_curve(val_labels, val_preds_continuous)
        roc_auc = auc(fpr, tpr)
        optimal_idx = np.argmax(tpr - fpr)
        optimal_threshold = thresholds[optimal_idx]
        pcc = np.corrcoef(val_labels, val_preds_continuous)[0, 1]
        avg_val_loss = np.mean(val_losses)

        metrics['val_loss'] = avg_val_loss
        metrics['Precision'] = precision
        metrics['Recall'] = recall
        metrics['Accuracy'] = accuracy
        metrics['F1 Score'] = f1
        metrics['ROC-AUC'] = roc_auc
        metrics['PCC'] = pcc
        metrics['optimal_threshold'] = optimal_threshold
        metrics['mean_neg_pred'] = mean_neg_pred
        metrics['mean_pos_pred'] = mean_pos_pred

        return metrics

    def _log_metrics(self, epoch: int, train_loss: float, val_metrics: Dict):
        """记录训练和验证指标。"""
        logger.info(f"Epoch {epoch}")
        logger.info(f"Train Loss: {train_loss:.4f}")
        for name, value in val_metrics.items():
            logger.info(f"{name}: {value:.4f}")

