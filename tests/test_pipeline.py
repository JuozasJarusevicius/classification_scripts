"""
Unit tests for the curriculum learning pipeline.
"""

import pytest
import tempfile
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from unittest.mock import Mock, patch

# Import from main module (assuming it's named curriculum_pipeline.py)
from curriculum_pipeline import (
    Config,
    DataConfig,
    TrainingConfig,
    CurriculumConfig,
    TextClassificationDataset,
    HardExampleMiningSampler,
    DataManager,
    MetricsComputer,
    ModelFactory,
    ModelType,
    CurriculumLearningPipeline,
)


class TestConfig:
    """Test configuration management."""
    
    def test_config_creation(self):
        """Test config creation with defaults."""
        config = Config()
        assert config.experiment_name == "curriculum_learning"
        assert config.use_wandb == True
        assert isinstance(config.data, DataConfig)
        assert isinstance(config.training, TrainingConfig)
        assert isinstance(config.curriculum, CurriculumConfig)
    
    def test_config_from_yaml(self, tmp_path):
        """Test loading config from YAML."""
        config_path = tmp_path / "test_config.yaml"
        
        # Create a simple test config
        config = Config(experiment_name="test_experiment")
        
        # Save to YAML
        config.to_yaml(config_path)
        
        # Load and verify
        loaded_config = Config.from_yaml(config_path)
        assert loaded_config.experiment_name == "test_experiment"
        assert isinstance(loaded_config.data, DataConfig)
        assert isinstance(loaded_config.training, TrainingConfig)
        assert isinstance(loaded_config.curriculum, CurriculumConfig)
        assert isinstance(loaded_config.data.data_dir, Path)
        assert isinstance(loaded_config.training.output_dir, Path)
    
    def test_config_paths_are_pathlib(self):
        """Test that path configs are Path objects."""
        config = Config()
        assert isinstance(config.data.data_dir, Path)
        assert isinstance(config.training.output_dir, Path)


# Module-level fixture for sample data
@pytest.fixture
def sample_data():
    """Create sample data for testing."""
    np.random.seed(42)
    n_samples = 100
    
    texts = [f"Sample text {i}" for i in range(n_samples)]
    labels = np.random.randint(0, 2, n_samples)
    
    df = pd.DataFrame({
        'text': texts,
        'label': labels,
        'sample_id': range(n_samples)
    })
    
    return df


class TestDataComponents:
    """Test data loading and processing components."""
    
    def test_dataset_creation(self, sample_data):
        """Test dataset creation."""
        tokenizer = Mock()
        tokenizer.return_value = {
            'input_ids': torch.ones(1, 512),
            'attention_mask': torch.ones(1, 512)
        }
        
        dataset = TextClassificationDataset(
            sample_data['text'].values,
            sample_data['label'].values,
            tokenizer,
            max_length=512
        )
        
        assert len(dataset) == len(sample_data)
        
        # Test single item
        item = dataset[0]
        assert 'input_ids' in item
        assert 'attention_mask' in item
        assert 'labels' in item
        assert item['labels'].dtype == torch.long
    
    def test_dataset_with_mismatched_lengths(self):
        """Test dataset creation with mismatched inputs."""
        tokenizer = Mock()
        
        with pytest.raises(ValueError, match="same length"):
            TextClassificationDataset(
                texts=np.array(['text1', 'text2']),
                labels=np.array([0]),
                tokenizer=tokenizer,
                max_length=512
            )
    
    def test_hard_example_sampler(self, sample_data):
        """Test hard example mining sampler."""
        labels = sample_data['label'].values
        difficulties = np.random.random(len(labels))
        
        sampler = HardExampleMiningSampler(
            labels,
            difficulty_scores=difficulties,
            hard_ratio=0.8
        )
        
        assert len(sampler) == len(labels)
        
        # Test iteration
        indices = list(sampler)
        assert len(indices) == len(labels)
        assert len(set(indices)) <= len(labels)
    
    def test_data_manager_validation(self, tmp_path, sample_data):
        """Test data manager validation."""
        config = DataConfig(data_dir=tmp_path)
        logger = Mock()
        
        # Save sample data
        data_path = tmp_path / "train.csv"
        sample_data.to_csv(data_path, index=False)
        
        manager = DataManager(config, logger)
        train_df, val_df, test_df = manager.load_data()
        
        # Check splits sum to original
        total_samples = len(train_df) + len(val_df) + len(test_df)
        assert total_samples == len(sample_data)
        
        # Check no overlap between splits
        train_ids = set(train_df['sample_id'])
        val_ids = set(val_df['sample_id'])
        test_ids = set(test_df['sample_id'])
        
        assert len(train_ids & val_ids) == 0
        assert len(train_ids & test_ids) == 0
        assert len(val_ids & test_ids) == 0


class TestMetrics:
    """Test metrics computation."""
    
    def test_metrics_computation(self):
        """Test metric calculation."""
        # Create mock predictions
        predictions = np.array([
            [0.2, 0.8],  # Predicts 1
            [0.9, 0.1],  # Predicts 0
            [0.3, 0.7],  # Predicts 1
            [0.8, 0.2],  # Predicts 0
        ])
        
        labels = np.array([1, 0, 1, 1])  # True labels
        
        eval_pred = Mock()
        eval_pred.predictions = predictions
        eval_pred.label_ids = labels
        
        metrics = MetricsComputer.compute_metrics(eval_pred)
        
        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1' in metrics
        assert 'false_positive_rate' in metrics
        assert 'false_negative_rate' in metrics
        
        # Check accuracy calculation
        expected_accuracy = 0.75  # 3 correct out of 4
        assert abs(metrics['accuracy'] - expected_accuracy) < 0.01


class TestModelFactory:
    """Test model creation."""
    
    @patch('curriculum_pipeline.AutoTokenizer')
    @patch('curriculum_pipeline.AutoModelForSequenceClassification')
    def test_model_creation(self, mock_model_class, mock_tokenizer_class):
        """Test model and tokenizer creation."""
        # Setup mocks
        mock_tokenizer = Mock()
        mock_model = Mock()
        mock_model.parameters.return_value = [torch.zeros(10)]
        mock_model.to.return_value = mock_model
        
        mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer
        mock_model_class.from_pretrained.return_value = mock_model
        
        # Create model
        model, tokenizer = ModelFactory.create_model_and_tokenizer(
            ModelType.BERT_BASE,
            num_labels=2,
            device='cpu'
        )
        
        assert model is not None
        assert tokenizer is not None
        mock_tokenizer_class.from_pretrained.assert_called_once()
        mock_model_class.from_pretrained.assert_called_once()


class TestIntegration:
    """Integration tests."""
    
    def test_small_pipeline_run(self, tmp_path, sample_data):
        """Test a small pipeline run."""
        # Setup directories
        data_dir = tmp_path / "data"
        output_dir = tmp_path / "output"
        data_dir.mkdir()
        
        # Save sample data
        sample_data.to_csv(data_dir / "train.csv", index=False)
        
        # Create config
        config = Config(
            data=DataConfig(data_dir=data_dir),
            training=TrainingConfig(
                output_dir=output_dir,
                num_epochs=1,
                max_steps=5,  # Very short for testing
                evaluation_strategy="no",
                save_strategy="no",
            ),
            curriculum=CurriculumConfig(enabled=False),
            use_wandb=False
        )
        
        # Test that we can create a pipeline without errors
        # Note: We're not actually running the full pipeline because it would require 
        # downloading models and take a long time. This is a smoke test.
        pipeline = CurriculumLearningPipeline(config)
        assert pipeline is not None
        assert pipeline.config == config