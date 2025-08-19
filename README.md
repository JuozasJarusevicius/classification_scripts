# Curriculum Learning Pipeline for Text Classification

A production-ready implementation of curriculum learning with hard example mining for text classification tasks.

## Features

### Core Capabilities
- **Curriculum Learning**: Progressive training from easy to hard examples
- **Hard Example Mining**: Intelligent sampling of difficult cases
- **Multiple Model Support**: DeBERTa, BERT, RoBERTa, XtremeDistil
- **Production Mode**: Combined train+validation for final training
- **Adaptive Learning**: Dynamic difficulty scoring and learning rate adjustment


## Installation

### Requirements
- Python 3.8+
- CUDA 11.0+ (for GPU support)

### Setup
```bash
# Clone repository
git clone https://github.com/yourorg/curriculum-learning
cd curriculum-learning

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Docker Setup
```bash
# Build image
docker build -t curriculum-learning .

# Run container
docker run -v $(pwd)/data:/app/data -v $(pwd)/output:/app/output curriculum-learning
```

## Usage

### Quick Start
```bash
# Run with default configuration
python curriculum_pipeline.py

# Run with custom config
python curriculum_pipeline.py --config my_config.yaml

# Override specific settings
python curriculum_pipeline.py --model BERT_BASE --output-dir ./experiments/bert
```

### Configuration

Create a `config.yaml` file:

```yaml
experiment_name: "my_experiment"
use_wandb: true

data:
  data_dir: "./data"
  text_column: "text"
  label_column: "label"
  max_length: 512

curriculum:
  enabled: true
  num_stages: 6
  hard_example_ratio: 0.8

training:
  model_type: "DEBERTA_V3_XSMALL"
  batch_size: 16
  learning_rate: 2e-5
  num_epochs: 10
```

### Data Format

Your CSV files should have at minimum:
- A text column (default: "text")
- A label column (default: "label")

Example:
```csv
text,label
"This is a positive example",1
"This is a negative example",0
```

## Architecture

### Module Structure
```
curriculum_pipeline.py
├── Configuration Layer
│   ├── Config (master config)
│   ├── DataConfig
│   ├── TrainingConfig
│   └── CurriculumConfig
├── Data Layer
│   ├── TextClassificationDataset
│   ├── HardExampleMiningSampler
│   └── DataManager
├── Training Layer
│   ├── CurriculumTrainer
│   ├── MetricsComputer
│   └── ModelFactory
└── Pipeline Layer
    └── CurriculumLearningPipeline
```

### Key Design Patterns

1. **Factory Pattern**: `ModelFactory` for creating models
2. **Strategy Pattern**: Swappable sampling strategies
3. **Builder Pattern**: Configuration construction
4. **Repository Pattern**: `DataManager` for data access
5. **Observer Pattern**: Logging and monitoring

## Development

### Running Tests
```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ -v --cov=curriculum_pipeline --cov-report=html

# Run specific test
pytest tests/test_pipeline.py::TestConfig -v
```

### Code Quality
```bash
# Format code
black curriculum_pipeline.py tests/

# Lint code
flake8 curriculum_pipeline.py
mypy curriculum_pipeline.py --ignore-missing-imports

# All checks
make lint
```

### Extending the Pipeline

#### Adding a New Model
```python
class ModelType(Enum):
    # Add your model
    MY_MODEL = "organization/my-model"

# Update ModelFactory if needed for special handling
```

#### Custom Sampling Strategy
```python
class MyCustomSampler(Sampler):
    def __init__(self, labels, **kwargs):
        # Your implementation
        pass
    
    def __iter__(self):
        # Return indices
        pass
```

#### Custom Metrics
```python
class CustomMetricsComputer(MetricsComputer):
    @staticmethod
    def compute_metrics(eval_pred):
        metrics = super().compute_metrics(eval_pred)
        # Add custom metrics
        metrics['custom_metric'] = calculate_custom(eval_pred)
        return metrics
```

## Monitoring

### WandB Integration
Track experiments with Weights & Biases:
```python
config.use_wandb = True
config.experiment_name = "your_project"
```

### Logged Metrics
- Training/validation loss
- Accuracy, precision, recall, F1
- False positive/negative rates
- Per-class metrics
- Learning rate schedules
- Gradient norms

## Citation

If you use this code in your research, please cite:
```bibtex
@software{curriculum_learning_pipeline,
  title = {Curriculum Learning Pipeline for Text Classification},
  author = {Your Name},
  year = {2024},
  url = {https://github.com/yourorg/curriculum-learning}
}
```

## License

MIT License - see LICENSE file for details
