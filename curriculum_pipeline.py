"""
Production-ready curriculum learning pipeline for text classification.
"""

import logging
import json
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, List, Tuple, Any, Union
from enum import Enum
import yaml

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EvalPrediction,
)
from tqdm.auto import tqdm
import wandb


# ========================
# Configuration Management
# ========================

class ModelType(Enum):
    """Supported model architectures."""
    DEBERTA_V3_XSMALL = "microsoft/deberta-v3-xsmall"
    XTREME_DISTIL = "microsoft/xtremedistil-l6-h256-uncased"
    BERT_BASE = "bert-base-uncased"
    ROBERTA_BASE = "roberta-base"


@dataclass
class DataConfig:
    """Data configuration."""
    data_dir: Path = Path("./data")
    train_file: str = "train.csv"
    val_file: Optional[str] = "val.csv"
    test_file: Optional[str] = "test.csv"
    text_column: str = "text"
    label_column: str = "label"
    max_length: int = 512
    test_size: float = 0.2
    val_size: float = 0.2
    random_seed: int = 42
    
    def __post_init__(self):
        self.data_dir = Path(self.data_dir)


@dataclass
class CurriculumConfig:
    """Curriculum learning configuration."""
    enabled: bool = True
    num_stages: int = 6
    stage_files: List[str] = field(default_factory=lambda: [f"part_{i}_fixed.csv" for i in range(1, 7)])
    full_dataset_file: str = "full_data_fixed.csv"
    hard_example_ratio: float = 0.8
    difficulty_update_frequency: int = 100
    use_production_dataset: bool = True  # Combine train+val for final training


@dataclass
class TrainingConfig:
    """Training configuration."""
    output_dir: Path = Path("./output")
    model_type: ModelType = ModelType.DEBERTA_V3_XSMALL
    batch_size: int = 2
    gradient_accumulation_steps: int = 1
    learning_rate: float = 1e-5
    num_epochs: int = 100
    max_steps: int = -1
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    gradient_clipping: float = 1.0
    fp16: bool = False
    evaluation_strategy: str = "steps"
    eval_steps: int = 500
    save_strategy: str = "steps"
    save_steps: int = 1000
    save_total_limit: int = 3
    logging_steps: int = 10
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "f1"
    greater_is_better: bool = True
    
    def __post_init__(self):
        self.output_dir = Path(self.output_dir)


@dataclass
class Config:
    """Master configuration."""
    data: DataConfig = field(default_factory=DataConfig)
    curriculum: CurriculumConfig = field(default_factory=CurriculumConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    experiment_name: str = "curriculum_learning"
    use_wandb: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    
    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "Config":
        """Load configuration from YAML file."""
        with open(path, 'r') as f:
            data = yaml.safe_load(f)
        
        # Convert string paths back to Path objects
        if 'data' in data and 'data_dir' in data['data']:
            data['data']['data_dir'] = Path(data['data']['data_dir'])
        if 'training' in data and 'output_dir' in data['training']:
            data['training']['output_dir'] = Path(data['training']['output_dir'])
            
        # Convert model_type string back to enum
        if 'training' in data and 'model_type' in data['training']:
            model_type_str = data['training']['model_type']
            if isinstance(model_type_str, str):
                data['training']['model_type'] = ModelType[model_type_str]
                
        # Reconstruct nested objects
        if 'data' in data:
            data['data'] = DataConfig(**data['data'])
        if 'training' in data:
            data['training'] = TrainingConfig(**data['training'])
        if 'curriculum' in data:
            data['curriculum'] = CurriculumConfig(**data['curriculum'])
            
        return cls(**data)
    
    def to_yaml(self, path: Union[str, Path]):
        """Save configuration to YAML file."""
        # Convert Path objects to strings for YAML serialization
        config_dict = asdict(self)
        if 'data' in config_dict and 'data_dir' in config_dict['data']:
            config_dict['data']['data_dir'] = str(config_dict['data']['data_dir'])
        if 'training' in config_dict and 'output_dir' in config_dict['training']:
            config_dict['training']['output_dir'] = str(config_dict['training']['output_dir'])
            
        # Convert ModelType enum to string for YAML serialization
        if 'training' in config_dict and 'model_type' in config_dict['training']:
            config_dict['training']['model_type'] = self.training.model_type.name
            
        with open(path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False)


# ========================
# Logging Setup
# ========================

def setup_logging(output_dir: Path, name: str = __name__) -> logging.Logger:
    """Setup structured logging."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create formatters
    file_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    console_formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%H:%M:%S'
    )
    
    # Setup handlers
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    # File handler
    file_handler = logging.FileHandler(output_dir / 'training.log')
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)
    
    return logger


# ========================
# Data Components
# ========================

class TextClassificationDataset(Dataset):
    """Text classification dataset with proper error handling."""
    
    def __init__(
        self,
        texts: np.ndarray,
        labels: np.ndarray,
        tokenizer,
        max_length: int,
        sample_ids: Optional[np.ndarray] = None
    ):
        if len(texts) != len(labels):
            raise ValueError(f"Texts ({len(texts)}) and labels ({len(labels)}) must have same length")
        
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.sample_ids = sample_ids if sample_ids is not None else np.arange(len(texts))
    
    def __len__(self) -> int:
        return len(self.texts)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt',
            add_special_tokens=True
        )
        
        item = {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long),
            'idx': idx,
            'sample_id': self.sample_ids[idx]
        }
        
        # Handle token_type_ids if present
        if 'token_type_ids' in encoding:
            item['token_type_ids'] = encoding['token_type_ids'].flatten()
        
        return item


class HardExampleMiningSampler(Sampler):
    """Efficient hard example mining sampler."""
    
    def __init__(
        self,
        labels: np.ndarray,
        difficulty_scores: Optional[np.ndarray] = None,
        hard_ratio: float = 0.8,
        random_seed: int = 42
    ):
        self.labels = np.array(labels)
        self.num_samples = len(labels)
        self.hard_ratio = hard_ratio
        self.rng = np.random.RandomState(random_seed)
        
        self.difficulty_scores = (
            np.array(difficulty_scores, dtype=np.float32)
            if difficulty_scores is not None
            else np.ones(self.num_samples, dtype=np.float32)
        )
        
        # Precompute class indices
        self.class_indices = {
            label: np.where(self.labels == label)[0]
            for label in np.unique(self.labels)
        }
    
    def __iter__(self):
        indices = []
        
        for label, label_indices in self.class_indices.items():
            # Sort by difficulty
            difficulties = self.difficulty_scores[label_indices]
            sorted_indices = label_indices[np.argsort(-difficulties)]
            
            # Split into hard and easy
            n_hard = int(len(sorted_indices) * self.hard_ratio)
            hard_indices = sorted_indices[:n_hard]
            easy_indices = sorted_indices[n_hard:]
            
            # Light shuffle for hard examples
            if len(hard_indices) > 1:
                hard_indices = self._light_shuffle(hard_indices)
            
            # Full shuffle for easy examples
            self.rng.shuffle(easy_indices)
            
            indices.extend(hard_indices)
            indices.extend(easy_indices)
        
        # Shuffle all indices
        self.rng.shuffle(indices)
        return iter(indices[:self.num_samples])
    
    def _light_shuffle(self, indices: np.ndarray) -> np.ndarray:
        """Light shuffle to maintain relative difficulty order."""
        indices = indices.copy()
        for i in range(0, len(indices) - 1, 2):
            if self.rng.random() < 0.5:
                indices[i], indices[i + 1] = indices[i + 1], indices[i]
        return indices
    
    def __len__(self) -> int:
        return self.num_samples


class DataManager:
    """Manages data loading and preprocessing."""
    
    def __init__(self, config: DataConfig, logger: logging.Logger):
        self.config = config
        self.logger = logger
    
    def load_data(self) -> Tuple[pd.DataFrame, ...]:
        """Load and split data with proper error handling."""
        self.logger.info(f"Loading data from {self.config.data_dir}")
        
        # Load full dataset
        full_path = self.config.data_dir / self.config.train_file
        if not full_path.exists():
            raise FileNotFoundError(f"Data file not found: {full_path}")
        
        df = pd.read_csv(full_path)
        self._validate_dataframe(df)
        
        # Add sample IDs if not present
        if 'sample_id' not in df.columns:
            df['sample_id'] = range(len(df))
        
        # Create splits
        train_df, test_df = self._create_split(
            df, self.config.test_size, stratify_col=self.config.label_column
        )
        train_df, val_df = self._create_split(
            train_df, self.config.val_size, stratify_col=self.config.label_column
        )
        
        self.logger.info(f"Data splits - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
        
        return train_df, val_df, test_df
    
    def load_curriculum_data(
        self, train_ids: set
    ) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Load curriculum learning stages."""
        if not self.config.data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {self.config.data_dir}")
        
        curriculum_data = []
        
        for stage_file in self.config.stage_files:
            stage_path = self.config.data_dir / stage_file
            if not stage_path.exists():
                self.logger.warning(f"Curriculum stage file not found: {stage_path}")
                continue
            
            df = pd.read_csv(stage_path)
            self._validate_dataframe(df)
            
            # Filter to training samples only
            if 'sample_id' in df.columns:
                df = df[df['sample_id'].isin(train_ids)]
            
            if len(df) > 0:
                X = df[self.config.text_column].values
                y = df[self.config.label_column].values
                ids = df.get('sample_id', range(len(df))).values
                curriculum_data.append((X, y, ids))
                self.logger.info(f"Loaded curriculum stage: {stage_file} ({len(df)} samples)")
        
        return curriculum_data
    
    def _validate_dataframe(self, df: pd.DataFrame):
        """Validate dataframe has required columns."""
        required_cols = [self.config.text_column, self.config.label_column]
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Check for nulls
        null_counts = df[required_cols].isnull().sum()
        if null_counts.any():
            self.logger.warning(f"Found null values: {null_counts.to_dict()}")
            df.dropna(subset=required_cols, inplace=True)
    
    def _create_split(
        self, df: pd.DataFrame, test_size: float, stratify_col: str
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Create train/test split with stratification."""
        train_idx, test_idx = train_test_split(
            df.index,
            test_size=test_size,
            random_state=self.config.random_seed,
            stratify=df[stratify_col] if stratify_col else None
        )
        return df.loc[train_idx].copy(), df.loc[test_idx].copy()


# ========================
# Training Components
# ========================

class MetricsComputer:
    """Compute and track metrics."""
    
    @staticmethod
    def compute_metrics(eval_pred: EvalPrediction) -> Dict[str, float]:
        """Compute classification metrics."""
        predictions = eval_pred.predictions
        if isinstance(predictions, tuple):
            predictions = predictions[0]
        
        predictions = np.argmax(predictions, axis=1)
        labels = eval_pred.label_ids
        
        # Get classification report as dict
        report = classification_report(
            labels, predictions, output_dict=True, zero_division=0
        )
        
        # Extract key metrics
        metrics = {
            'accuracy': report['accuracy'],
            'precision': report['weighted avg']['precision'],
            'recall': report['weighted avg']['recall'],
            'f1': report['weighted avg']['f1-score'],
        }
        
        # Add per-class metrics
        for label in ['0', '1']:
            if label in report:
                metrics[f'class_{label}_precision'] = report[label]['precision']
                metrics[f'class_{label}_recall'] = report[label]['recall']
                metrics[f'class_{label}_f1'] = report[label]['f1-score']
        
        # Calculate error rates
        cm = confusion_matrix(labels, predictions)
        if len(cm) == 2:
            tn, fp, fn, tp = cm.ravel()
            metrics['false_positive_rate'] = fp / (fp + tn) if (fp + tn) > 0 else 0
            metrics['false_negative_rate'] = fn / (fn + tp) if (fn + tp) > 0 else 0
        
        return metrics


class CurriculumTrainer(Trainer):
    """Enhanced trainer with curriculum learning support."""
    
    def __init__(
        self,
        *args,
        curriculum_config: Optional[CurriculumConfig] = None,
        curriculum_datasets: Optional[List[Dataset]] = None,
        production_dataset: Optional[Dataset] = None,
        logger: Optional[logging.Logger] = None,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.curriculum_config = curriculum_config
        self.curriculum_datasets = curriculum_datasets or []
        self.production_dataset = production_dataset
        self.logger = logger or logging.getLogger(__name__)
        
        # Curriculum state
        self.current_stage = 0
        self.curriculum_complete = False
        self.steps_in_stage = 0
        self.steps_per_stage = self._calculate_steps_per_stage()
        
        # Difficulty tracking
        self.sample_difficulties = {}
        self.loss_history = {}
    
    def _calculate_steps_per_stage(self) -> int:
        """Calculate steps per curriculum stage."""
        if not self.curriculum_datasets:
            return 0
        
        total_samples = sum(len(d) for d in self.curriculum_datasets)
        total_steps = total_samples // self.args.train_batch_size
        return max(1, total_steps // len(self.curriculum_datasets))
    
    def get_train_dataloader(self) -> DataLoader:
        """Get appropriate dataloader based on curriculum stage."""
        # Select dataset
        if not self.curriculum_complete and self.curriculum_datasets:
            dataset = self.curriculum_datasets[self.current_stage]
            self.logger.info(f"Training on curriculum stage {self.current_stage + 1}/{len(self.curriculum_datasets)}")
        elif self.production_dataset is not None:
            dataset = self.production_dataset
            if not self.curriculum_complete:
                self.logger.info("Curriculum complete! Training on full production dataset")
                self.curriculum_complete = True
        else:
            dataset = self.train_dataset
        
        # Create sampler
        if hasattr(dataset, 'sample_ids'):
            difficulties = [
                self.sample_difficulties.get(sid, 1.0)
                for sid in dataset.sample_ids
            ]
        else:
            difficulties = None
        
        sampler = HardExampleMiningSampler(
            dataset.labels,
            difficulty_scores=difficulties,
            hard_ratio=self.curriculum_config.hard_example_ratio if self.curriculum_config else 0.8
        )
        
        return DataLoader(
            dataset,
            batch_size=self.args.train_batch_size,
            sampler=sampler,
            collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=True
        )
    
    def training_step(
        self, model: nn.Module, inputs: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Enhanced training step with curriculum progression."""
        # Check curriculum progression
        if not self.curriculum_complete and self.curriculum_datasets:
            self.steps_in_stage += 1
            
            if self.steps_in_stage >= self.steps_per_stage:
                self.current_stage += 1
                self.steps_in_stage = 0
                
                if self.current_stage >= len(self.curriculum_datasets):
                    self.curriculum_complete = True
                else:
                    self._train_dataloader = None  # Force dataloader refresh
        
        # Standard training step
        model.train()
        inputs = self._prepare_inputs(inputs)
        
        with self.compute_loss_context_manager():
            loss = self.compute_loss(model, inputs, return_outputs=False)
        
        if self.args.gradient_accumulation_steps > 1:
            loss = loss / self.args.gradient_accumulation_steps
        
        self.accelerator.backward(loss)
        
        return loss.detach()
    
    def compute_loss(
        self,
        model: nn.Module,
        inputs: Dict[str, torch.Tensor],
        return_outputs: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Any]]:
        """Compute loss with difficulty tracking."""
        labels = inputs.pop("labels")
        sample_ids = inputs.pop("sample_id", None)
        inputs.pop("idx", None)  # Remove idx if present
        
        outputs = model(**inputs, labels=labels)
        
        # Track per-sample difficulties
        if self.model.training and sample_ids is not None:
            with torch.no_grad():
                per_sample_losses = F.cross_entropy(
                    outputs.logits, labels, reduction='none'
                )
                
                for sid, loss_val in zip(sample_ids, per_sample_losses):
                    sid_val = sid.item() if torch.is_tensor(sid) else sid
                    loss_val = loss_val.item()
                    
                    # Update loss history
                    if sid_val not in self.loss_history:
                        self.loss_history[sid_val] = []
                    
                    self.loss_history[sid_val].append(loss_val)
                    if len(self.loss_history[sid_val]) > 10:
                        self.loss_history[sid_val].pop(0)
                    
                    # Update difficulty score
                    if len(self.loss_history[sid_val]) >= 3:
                        self.sample_difficulties[sid_val] = np.mean(self.loss_history[sid_val])
        
        return (outputs.loss, outputs) if return_outputs else outputs.loss


# ========================
# Model Factory
# ========================

class ModelFactory:
    """Factory for creating models and tokenizers."""
    
    @staticmethod
    def create_model_and_tokenizer(
        model_type: ModelType,
        num_labels: int = 2,
        device: str = 'cuda'
    ) -> Tuple[nn.Module, Any]:
        """Create model and tokenizer with proper error handling."""
        model_name = model_type.value
        
        try:
            # Load tokenizer
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            
            # Load model
            model = AutoModelForSequenceClassification.from_pretrained(
                model_name,
                num_labels=num_labels,
                ignore_mismatched_sizes=True
            )
            
            # Move to device
            model = model.to(device)
            
            # Log model info
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            
            logging.info(f"Loaded model: {model_name}")
            logging.info(f"Total parameters: {total_params:,}")
            logging.info(f"Trainable parameters: {trainable_params:,}")
            
            return model, tokenizer
            
        except Exception as e:
            logging.error(f"Failed to load model {model_name}: {e}")
            raise


# ========================
# Main Pipeline
# ========================

class CurriculumLearningPipeline:
    """Main pipeline for curriculum learning."""
    
    def __init__(self, config: Config):
        self.config = config
        self.setup_environment()
        self.logger = setup_logging(config.training.output_dir)
        
        # Save configuration
        config_path = config.training.output_dir / 'config.yaml'
        config.to_yaml(config_path)
        self.logger.info(f"Configuration saved to {config_path}")
    
    def setup_environment(self):
        """Setup directories and environment."""
        self.config.training.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set random seeds
        np.random.seed(self.config.data.random_seed)
        torch.manual_seed(self.config.data.random_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.config.data.random_seed)
        
        # Initialize wandb if enabled
        if self.config.use_wandb:
            wandb.init(
                project=self.config.experiment_name,
                config=asdict(self.config),
                dir=str(self.config.training.output_dir)
            )
    
    def run(self):
        """Run the complete training pipeline."""
        try:
            # Load data
            data_manager = DataManager(self.config.data, self.logger)
            train_df, val_df, test_df = data_manager.load_data()
            
            # Create model and tokenizer
            model, tokenizer = ModelFactory.create_model_and_tokenizer(
                self.config.training.model_type,
                device=self.config.device
            )
            
            # Prepare datasets
            datasets = self._prepare_datasets(
                train_df, val_df, test_df, tokenizer, data_manager
            )
            
            # Setup training arguments
            training_args = self._create_training_arguments()
            
            # Create trainer
            trainer = CurriculumTrainer(
                model=model,
                args=training_args,
                train_dataset=datasets['train'],
                eval_dataset=datasets['val'],
                tokenizer=tokenizer,
                compute_metrics=MetricsComputer.compute_metrics,
                curriculum_config=self.config.curriculum,
                curriculum_datasets=datasets.get('curriculum', []),
                production_dataset=datasets.get('production'),
                logger=self.logger
            )
            
            # Train
            self.logger.info("Starting training...")
            train_result = trainer.train()
            
            # Evaluate
            self.logger.info("Evaluating on test set...")
            test_results = trainer.evaluate(datasets['test'])
            
            # Save results
            self._save_results(train_result, test_results)
            
            # Cleanup
            if self.config.use_wandb:
                wandb.finish()
            
            return trainer, test_results
            
        except Exception as e:
            self.logger.error(f"Pipeline failed: {e}", exc_info=True)
            raise
    
    def _prepare_datasets(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        tokenizer: Any,
        data_manager: DataManager
    ) -> Dict[str, Dataset]:
        """Prepare all datasets."""
        datasets = {}
        
        # Standard datasets
        datasets['train'] = TextClassificationDataset(
            train_df[self.config.data.text_column].values,
            train_df[self.config.data.label_column].values,
            tokenizer,
            self.config.data.max_length,
            train_df['sample_id'].values
        )
        
        datasets['val'] = TextClassificationDataset(
            val_df[self.config.data.text_column].values,
            val_df[self.config.data.label_column].values,
            tokenizer,
            self.config.data.max_length
        )
        
        datasets['test'] = TextClassificationDataset(
            test_df[self.config.data.text_column].values,
            test_df[self.config.data.label_column].values,
            tokenizer,
            self.config.data.max_length
        )
        
        # Curriculum datasets
        if self.config.curriculum.enabled:
            train_ids = set(train_df['sample_id'].values)
            curriculum_data = data_manager.load_curriculum_data(train_ids)
            
            datasets['curriculum'] = [
                TextClassificationDataset(X, y, tokenizer, self.config.data.max_length, ids)
                for X, y, ids in curriculum_data
            ]
        
        # Production dataset (train + val)
        if self.config.curriculum.use_production_dataset:
            combined_df = pd.concat([train_df, val_df], ignore_index=True)
            datasets['production'] = TextClassificationDataset(
                combined_df[self.config.data.text_column].values,
                combined_df[self.config.data.label_column].values,
                tokenizer,
                self.config.data.max_length,
                combined_df['sample_id'].values
            )
        
        return datasets
    
    def _create_training_arguments(self) -> TrainingArguments:
        """Create training arguments from config."""
        return TrainingArguments(
            output_dir=str(self.config.training.output_dir),
            num_train_epochs=self.config.training.num_epochs,
            max_steps=self.config.training.max_steps,
            per_device_train_batch_size=self.config.training.batch_size,
            per_device_eval_batch_size=self.config.training.batch_size * 4,
            gradient_accumulation_steps=self.config.training.gradient_accumulation_steps,
            warmup_ratio=self.config.training.warmup_ratio,
            weight_decay=self.config.training.weight_decay,
            learning_rate=self.config.training.learning_rate,
            lr_scheduler_type='cosine',
            logging_dir=str(self.config.training.output_dir / 'logs'),
            logging_steps=self.config.training.logging_steps,
            evaluation_strategy=self.config.training.evaluation_strategy,
            eval_steps=self.config.training.eval_steps,
            save_strategy=self.config.training.save_strategy,
            save_steps=self.config.training.save_steps,
            save_total_limit=self.config.training.save_total_limit,
            load_best_model_at_end=self.config.training.load_best_model_at_end,
            metric_for_best_model=self.config.training.metric_for_best_model,
            greater_is_better=self.config.training.greater_is_better,
            fp16=self.config.training.fp16,
            dataloader_num_workers=4,
            remove_unused_columns=False,
            report_to=['wandb'] if self.config.use_wandb else ['none'],
            max_grad_norm=self.config.training.gradient_clipping,
        )
    
    def _save_results(
        self,
        train_result: Any,
        test_results: Dict[str, float]
    ):
        """Save training results."""
        results_path = self.config.training.output_dir / 'results.json'
        
        results = {
            'train_results': {
                'global_step': train_result.global_step,
                'training_loss': train_result.training_loss,
            },
            'test_results': test_results,
            'config': asdict(self.config)
        }
        
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        self.logger.info(f"Results saved to {results_path}")
        
        # Log key metrics
        self.logger.info("=" * 50)
        self.logger.info("Final Test Results:")
        for metric, value in test_results.items():
            if metric.startswith('eval_'):
                metric = metric[5:]
            self.logger.info(f"  {metric}: {value:.4f}")
        self.logger.info("=" * 50)


# ========================
# CLI Interface
# ========================

def main():
    """Main entry point with CLI."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Curriculum Learning Pipeline")
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--model',
        type=str,
        choices=[m.name for m in ModelType],
        help='Override model type'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        help='Override output directory'
    )
    parser.add_argument(
        '--data-dir',
        type=str,
        help='Override data directory'
    )
    parser.add_argument(
        '--no-wandb',
        action='store_true',
        help='Disable wandb logging'
    )
    
    args = parser.parse_args()
    
    # Load configuration
    if Path(args.config).exists():
        config = Config.from_yaml(args.config)
    else:
        config = Config()
    
    # Override configuration from CLI
    if args.model:
        config.training.model_type = ModelType[args.model]
    if args.output_dir:
        config.training.output_dir = Path(args.output_dir)
    if args.data_dir:
        config.data.data_dir = Path(args.data_dir)
    if args.no_wandb:
        config.use_wandb = False
    
    # Run pipeline
    pipeline = CurriculumLearningPipeline(config)
    trainer, results = pipeline.run()
    
    print(f"\n✨ Training completed successfully!")
    print(f"📊 Final test F1 score: {results.get('eval_f1', 0):.4f}")


if __name__ == "__main__":
    main()