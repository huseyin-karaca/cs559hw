## Bilkent University 2025-2026 FALL SEMESTER CS559 DEEP LEARNING HOMEWORK
## Authors

Abdullah Şamil Namlı
21901390
namli@ee.bilkent.edu.tr

Hüseyin Karaca
22401376
huseyin.karaca@bilkent.edu.tr


## Brief Summary of Content for Source Files

### `main.py`
The main entry point for our code. It handles command-line arguments, loads and parses YAML configuration file to load configurations for different experiments. It calls our train function.

### `model.py`
The model build module which contains custom CNN architecture builder, optimizer selection function, loss function selection function, weight initializer selection function etc. It also rounds predictions before computing MAE via `RoundingMAE` 

### `train.py`
This file contains dataset utilities such as dataset loading, label parsing from filenames, and contains the main training function with reproducible random seed setting, model compilation and training, callbacks (early stopping, checkpointing), evaluation on validation and test sets, history plotting, and qualitative example visualizations

### `run_experiments.py`
This module runs multiple experiments from a configuration file (.yaml file as implemented in our experiments).

### `inference.py`
This script loads a trained model and evaluates it on the test dataset.

### `config.yaml and experiments_task*.yaml Files`
These are the hyperparameter configurations we have used throghout the experiments in our project. 


## Installation

1. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```
2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Basic Usage

```bash
python main.py --config config.yaml
```

### Batch Experiments

Run multiple experiments with different configurations:

```bash
python run_experiments.py --experiments experiments_task1_architecture.yaml
```

Example `experiments.yaml`:
```yaml
base_config: config.yaml

experiments:
  - name: high_dropout
    config:
      model:
        dropout_rate: 0.5
        
  - name: low_dropout
    config:
      model:
        dropout_rate: 0.2
```

### Inference After Downloading .h5 file of Our Best Model From Google Drive Link 
python inference.py --model final_model.h5 --data ./data

### With Configuration Overrides

Override the data directory:
```bash
python main.py --config config.yaml data.root_dir=/path/to/your/dataset
```

Override multiple parameters:
```bash
python main.py --config config.yaml \
    data.root_dir=/path/to/data \
    training.epochs=100 \
    training.batch_size=32 \
    model.dropout_rate=0.5
```

## Data Format

The dataset should be organized in pre-split folders:

```
data/
├── training/
│   ├── 1_img001.jpg
│   ├── 2_img002.jpg
│   ├── 3_img003.jpg
│   └── ...
├── validation/
│   ├── 1_img101.jpg
│   ├── 2_img102.jpg
│   └── ...
└── test/
    ├── 1_img201.jpg
    ├── 2_img202.jpg
    └── ...
```

**Requirements:**
- Images should be named with the format: `<label>_<identifier>.<ext>`
  - Example: `3_image001.jpg` (label = 3)
  - Supported extensions: `.jpg`, `.jpeg`, `.png`
- Three folders required: `training/`, `validation/`, `test/`
- All `.jpg` files in each folder will be loaded automatically

## Configuration

The `config.yaml` file contains all hyperparameters and settings:

- **experiment**: Name and random seed
- **output**: Where to save results
- **data**: Dataset path, image size, augmentation settings, split ratios
- **model**: Architecture configuration (conv blocks, dense layers, regularization)
- **training**: Optimizer, loss, epochs, batch size, callbacks

## Output

After training, results are saved to `runs/<timestamp>__<experiment_name>/`:

## Example Workflow

1. **Organize your dataset** into the required folder structure:
   ```
   data/
   ├── training/
   ├── validation/
   └── test/
   ```
2. **Edit config.yaml** to set your data path (or use default `./data`):
   ```yaml
   data:
     root_dir: ./data
   ```
3. **Run training**:
   ```bash
   python main.py --config config.yaml
   ```
4. **Check results** in the `runs/` directory


## Requirements

- Python 3.8+
- TensorFlow 2.12+
- See `requirements.txt` for complete list

 
