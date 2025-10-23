# Fast-J Neural Network
A machine learning framework for emulating Fast-J photolysis rate calculations
using neural networks. This project enables quick prediction of photolysis rates
from aerosol optical properties, replacing radiative transfer calculations with
near-instantaneous neural network inference.

## Training/Testing Options
1. Create synthetic training data, test with ACTIVATE 
2. Train with ACTIVATE (RSP), test with ACTIVATE
3. Train with ACTIVATE (HSRL), test with ACTIVATE
4. Train with All ACTIVATE (RSP+HSRL), test with ACTIVATE
5. Train with current phase function assumtion (i.e., H-G), test with ACTIVATE
6. Train with Mie (i.e., H-G), test with ACTIVATE

## Open Questions/Concerns Regarding Testing/Training
1. To minimize necessary predictions, we begin with training to emulate only
   the surface photolyis rate. There are also options to train on the entire
   column (sooo many predictions) or the column integrated value. 
2. Do we train for all species (significantly increases the number of
   predictions needed)?
3. What activation function is best?
4. Data Generation:
    1. What is ideal parameter range?
    2. What is best sampling method?
    3. What is appropriate training/testing data size and ratio?
    4. How do we physically produce aerosol properties for each wavelength?
       Currently we use Angstrom.
5. Is log-scaled loss better?
6. What are appropriate values for training parameters such as batch size,
   learning rate, number of epochs, and patience? 
7. Best activation function and dropout rate?

## Project Overview
**Scientific Goal**: Understand how aerosol optical and microphysical properties
impact tropospheric photolysis rates relevant to air quality and new particle formation.

**The Challenge**: Fast-J COULD be computationally expensive when exploring large
parameter spaces of aerosol/cloud properties. However, the idea here is if the radiative
transfer scheme within Fast-J were to be updated, we have the framework to
train with these new data and significantly speed up photolysis rate
calculations while using much more rigorous radiative transfer. With polarimetric
remote sensing enabling better aerosol retrievals, we need efficient ways to compute
photolysis rates for diverse aerosol conditions.

**The Solution**: Train a neural network to learn the Fast-J input-output relationship,
achieving significant speedup while maintaining >90% accuracy (R2 > 0.90 for most species,
R2 > 0.95 for troposphere-relevant species).

## Key Features
### Data Generation (`generate_training_data.py`)
- **Multiple Sampling Methods**:
  - **Latin Hypercube Sampling (LHS)** - Recommended for efficient parameter space coverage
  - **Uniform Random Sampling** - Simple but requires more samples
  - **Grid Sampling** - Systematic coverage but computationally expensive (n⁴ samples)

- **Flexible Output Processing**:
  - `surface_only` - Extract surface-level j-values (most common)
  - `altitude_integrated` - Average j-values across altitude range
  - `full_2d` - Keep full 2D altitude × species structure

- **Robust Checkpointing**:
  - Incremental saving every N samples
  - Resume from interruptions
  - Multiple formats supported (NumPy, Zarr, HDF5)

- **Parameter Space**:
  - AOD (Aerosol Optical Depth) at 550nm Default: 0.02 - 2.0
  - SSA (Single Scattering Albedo) Default: 0.70 - 1.00
  - G (Asymmetry Parameter) Default: 0.50 - 0.85
  - Height Default: 500 - 5000 m
  - 27 wavelengths

### Neural Network Training (`fastj_nn_emulator.py`)
- **Model Architectures**:
  - Multi-Layer Perceptron (MLP) with configurable hidden layers
  - ResNet with skip connections for deeper networks

- **Advanced Training Features**:
  - **Log-scaled MSE loss** - Handles j-values spanning 10+ orders of magnitude
  - **Early stopping** - Automatic termination when validation loss plateaus
  - **Learning rate scheduling** - Reduce LR on plateau for fine-tuning
  - **Data normalization** - StandardScaler for inputs and log-transform for outputs

- **Comprehensive Evaluation**:
  - Train/validation/test split (70/15/15%)
  - Per-species R2 scores
  - Scatter plots with 1:1 lines
  - Training history visualization

## Installation

### Quick Install (recommended)

```bash
# clone the repository
git clone https://github.com/......
cd fastj-nn-emulator

# create/activate a virtual environment with python 3.12 (for compatibility issues)
python3.12 -m venv fastj_env_py312
source fastj_env_py312/bin/activate

# install dependencies with pip
pip install torch==2.2.2 numpy==1.24.4 matplotlib scikit-learn scipy pyyaml

# verify installation
python -c "from fastj_nn import FastJPredictor; print('Installation
successful!')"
```

## What is Installed
Package structure:
```
fastj-nn-emulator/
|--- setup.py               # Installation configuration (currently not used)
|--- requirements.txt       # Dependencies
|--- README.md
|--- configs/               # Configuration files
    |--- data_generation_default.yaml
    |--- training_default.yaml
|--- fastj_nn/
    |--- __init__.py        # Package initialization 
    |--- multiRunFastJ.py   # Fast-J interface
    |--- generate_training_data.py
    |--- train_nn.py
    |--- test_nn.py
|--- examples/
    |--- 01_generate_data.py
    |--- 02_train_model.py
```

### Dependencies 

The installation automatically installs:
- `torch` (≥2.0.0) - Neural network framework
- `numpy` (≥1.20.0) - Numerical computing
- `matplotlib` (≥3.3.0) - Visualization
- `scikit-learn` (≥0.24.0) - Data preprocessing
- `pyyaml` (≥5.4.0) - Configuration files
- `scipy` (≥1.7.0) - Scientific computing


## Quick Start

### Step 1: Generate Training Data

Create or edit `configs/data_generation_default.yaml`:

```yaml
# Data generation configuration
sampling:
  method: lhs              # 'lhs', 'random', or 'grid'
  n_samples: 2000
  random_seed: 42

parameters:
  aod_range: [0.02, 2.0]   # Aerosol optical depth at 550nm
  ssa_range: [0.70, 1.00]  # Single scattering albedo
  g_range: [0.50, 0.85]    # Asymmetry parameter
  height_range: [500, 5000] # Aerosol layer height (meters)

fastj:
  executable_path: "./fastJX"
  
output:
  dir: "training_data"
  run_name: "my_training_run"
  flatten_method: "surface_only"
  save_format: "numpy"
  incremental_save: true
  save_every: 50

visualization:
  enabled: true
```

### Step 2: Generate Training Data
This is to be called from the main directory (fastj-nn-emulator)
```bash
# Use config file (recommended)
python -m fastj_nn.generate_training_data --config
configs/data_generation_default.yaml

# Or use all defaults
python -m fastj_nn.generate_training_data
```

**What this creates:**
- `training_data/my_training_run_results.npz` - J-values from Fast-J
- `training_data/my_training_run_metadata.json` - Run metadata
- `training_data/checkpoint.json` - Progress tracking
- `parameter_sampling.png` - Visualization of parameter coverage
- `example_spectralAOD.png` - Sample spectral AOD, SSA, G

**Time estimate:** Depends higly on your system (~0.5 - 2 hours)

### Step 3: Configure Training

Create or edit `configs/training_default.yaml`:

```yaml
# Training configuration
data:
  output_dir: "training_data"
  run_name: "my_training_run"  # Must match data generation run_name
  
model:
  type: "mlp"  # 'mlp' or 'resnet'
  hidden_dims: [512, 256, 128, 64]
  dropout: 0.2
  activation: "relu"
  output_activation: "softplus"

training:
  batch_size: 32
  learning_rate: 0.0001
  max_epochs: 500
  patience: 20

loss:
  use_log_scaled: true  # recommended for j-values
  
data_processing:
  input_scaling: "standard"
  output_scaling: "log"
  train_ratio: 0.7
  val_ratio: 0.15

optimizer:
  use_scheduler: true
  scheduler_patience: 5
  scheduler_factor: 0.5

output:
  model_save_path: "fastj_model_best.pth"
  scalers_save_path: "fastj_scalers.pkl"
  save_training_history: true
  save_predictions_plot: true
```

### Step 4: Train Neural Network

```bash
# Using config file (recommended)
python -m fastj_nn.train_emulator --config configs/training_default.yaml

# Or with command-line overrides python -m fastj_nn.train_emulator \
    --config configs/training_default.yaml \
    --lr 0.0005 \
    --epochs 300

# Or use all defaults
python -m fastj_nn.train_emulator
```

**What this creates:**
- `fastj_model_best.pth` - Trained model weights
- `fastj_scalers.pkl` - Input/output normalization scalers
- `training_history.png` - Loss curves over epochs
- `predictions.png` - Scatter plots showing model performance

**Expected output:**
```
============================================================
Fast-J Neural Network Emulator - Training Pipeline
============================================================

Configuration:
  Data run: my_training_run
  Model type: mlp
  Hidden dims: [512, 256, 128, 64]
  Learning rate: 0.0001
  ...

Training:
  Epoch 10/500 - Train Loss: 0.1234 - Val Loss: 0.1289
  Epoch 20/500 - Train Loss: 0.0567 - Val Loss: 0.0589
  ...
  New best model saved (val_loss: 0.0234)
  
Early stopping triggered at epoch 87
Best validation loss: 0.0234

Overall Test R²: 0.956
Training complete!
```

### Step 5: Use Your Trained Model

```python
from fastj_nn import FastJPredictor
import numpy as np

# Load your trained model
predictor = FastJPredictor(
    model_path='fastj_model_best.pth',
    scalers_path='fastj_scalers.pkl'
)

# Prepare aerosol properties (27 wavelengths each)
aod = np.array([...])  # Aerosol optical depth spectrum
ssa = np.array([...])  # Single scattering albedo spectrum  
g = np.array([...])    # Asymmetry parameter spectrum
height = 1000.0        # Aerosol layer height in meters

# Single prediction
j_values = predictor.predict_single(aod, ssa, g, height)

# Batch predictions (multiple aerosol scenarios)
j_values_batch = predictor.predict(aod_batch, ssa_batch, g_batch, height_batch)

print(f"Predicted {len(j_values)} photolysis rates in <1ms!")
print(f"Shape: {j_values.shape}")  # (n_species,)
```

## Usage Examples

### Example 1: quick start with defaults

```bash
# generate 2000 samples with default settings
python -m fastj_nn.generate_training_data

# train with default architecture
python -m fastj_nn.train_nn

# use the model
python -c "
from fastj_nn import FastJPredictor
predictor = FastJPredictor.from_checkpoint('fastj_model_best.pth')
print('Model ready!')
"
```

### Example 2: Custom config

```bash
# Create custom fig
cp configs/default.yaml configs/high_aod_test.yaml
# Edit high_aod_test.yaml: increase minimum of aod_range to 0.5 or 0.6

# Generate data
python -m fastj_nn.generate_training_data \
    --config configs/high_aod_test.yaml \

# Train with adjusted learning rate
python -m fastj_nn.train_nn \
    --config configs/training_default.yaml \
    --run-name high_aod_test \
    --lr 0.00005
```

### Example 3: Using as a Python Library

```python
# In your own script
from fastj_nn import FastJPredictor
from fastj_nn.generate_training_data import create_aerosol_spectrum

# Load model
model = FastJPredictor.from_checkpoint('fastj_model_best.pth')

# Create aerosol spectrum programatically
wavelengths = np.linspace(289, 850, 27)
aod_550 = 0.5
angstrom_exponent = 1.3  # can range widely depending on aerosol type typically 0.5-2.0
aod_spectrum = aod_550 * (wavelengths / 550) ** angstrom_exponent
ssa_spectrum = np.full(27, 0.92)  # Constant SSA
g_spectrum = np.full(27, 0.65)  # Constant g

# Predict
j_values = model.predict_single(aod_spectrum, ssa_spectrum, g_spectrum, height=2000)

# Print value for NO2 as an example
print(f"NO2 photolysis rate: {j_values[15]:.2e} s-1")
```

## Configuration Guide

### Data Generation Configuration (`configs/default.yaml`)

```yaml
sampling:
  method: lhs               # Sampling strategy
                            # Options: 'lhs' (best), 'random', 'grid'
  n_samples: 2000           # Number of samples (more = better coverage)
  random_seed: 42           # For reproducibility

parameters:
  aod_range: [0.02, 2.0]    # Min/max AOD at 550nm
  ssa_range: [0.70, 1.00]   # Min/max single scattering albedo
  g_range: [0.50, 0.85]     # Min/max asymmetry parameter
  height_range: [500, 5000] # Min/max layer height (meters)

fastj:
  executable_path: "./fastJX"  # Path to Fast-J executable

output:
  dir: "training_data"            # Output directory
  run_name: "default_training"    # Unique name for this run
  flatten_method: "surface_only"  # How to process j-values
                                  # Options: 'surface_only', 'altitude_integrated', 'full_2d'
  save_format: "numpy"            # File format
                                  # Options: 'numpy', 'zarr', 'hdf5'
  incremental_save: true          # Save progress periodically
  save_every: 50                  # Save every N samples

visualization:
  enabled: true                   # Generate parameter sampling plots
```

**Key parameters to adjust:**
- `n_samples`: 1000 (quick test), 2000-5000 ("production"), 10000+ (high precision)
- `method`: Always use `lhs` unless you have a specific reason
- `aod_range`: Adjust based on your application (urban = 0.5-2.0, clean = 0.02-0.2)
- `flatten_method`: Use `surface_only` for most applications or integrated

### Training Configuration (`configs/training_default.yaml`)

```yaml
data:
  output_dir: "training_data"
  run_name: "default_training"    # Must match generation run_name!

model:
  type: "mlp"                     # Architecture type
                                  # Options: 'mlp' (recommended), 'resnet' (advanced)
  hidden_dims: [512, 256, 128, 64]  # Layer sizes
  dropout: 0.2                    # Dropout rate (0.0-0.5)
  activation: "relu"              # Activation function
                                  # Options: 'relu', 'leakyrelu', 'elu', 'gelu'
  output_activation: "softplus"   # Final layer activation
                                  # Use 'softplus' with log-scaled loss!

training:
  batch_size: 32         # Samples per batch (16-128)
  learning_rate: 0.0001  # Step size (0.00001-0.001)
  max_epochs: 500        # Maximum training epochs
  patience: 20           # Early stopping patience

loss:
  use_log_scaled: true   # Recommended to use log-scaled loss for j-values

data_processing:
  input_scaling: "standard"  # Input normalization
                             # Options: 'standard', 'minmax', 'none'
  output_scaling: "log"      # Output normalization
                             # Options: 'log' (best), 'standard', 'minmax', 'none'
  train_ratio: 0.7           # Training set fraction
  val_ratio: 0.15            # Validation set fraction
                             # Test = 1 - train - val = 0.15

optimizer:
  use_scheduler: true        # Enable learning rate scheduling
  scheduler_patience: 5      # Reduce LR after N epochs without improvement
  scheduler_factor: 0.5      # Multiply LR by this factor

output:
  model_save_path: "fastj_model_best.pth"
  scalers_save_path: "fastj_scalers.pkl"
  save_training_history: true
  save_predictions_plot: true
```

**Key parameters to adjust:**
- `hidden_dims`: Start with [256, 128, 64], increase if R2 < 0.90
- `learning_rate`: Lower (0.00005) for ResNet, higher (0.0005) if training is slow
- `dropout`: Increase (0.3-0.5) if overfitting, decrease (0.1) if underfitting
- `batch_size`: Larger (64-128) for stable training, smaller (16) if memory limited

**Critical settings (don't change unless you know why):**
- `use_log_scaled: true` - Essential for j-values spanning 10+ orders of magnitude
- `output_scaling: "log"` - Works with log-scaled loss
- `output_activation: "softplus"` - Ensures positive outputs

---

## Reproducibility Best Practices

### 1. Always Use Config Files for Important Runs

```bash
# Good: Reproducible
python -m fastj_nn.generate_training_data --config configs/paper_v1.yaml
python -m fastj_nn.train_emulator --config configs/training_paper_v1.yaml

# Less good: Hard to reproduce
python -m fastj_nn.generate_training_data --n-samples 3000 --method lhs
```

### 2. Version Your Configs

```bash
configs/
├── paper_v1_data.yaml
├── paper_v1_training.yaml
├── experiment_high_aod.yaml
└── experiment_clean_conditions.yaml
```

### 3. Document Your Runs

```bash
# Save configs with results
cp configs/paper_v1_data.yaml results/paper_v1/
cp configs/paper_v1_training.yaml results/paper_v1/

# Add metadata
echo "Generated: $(date)" > results/paper_v1/metadata.txt
echo "Git commit: $(git rev-parse HEAD)" >> results/paper_v1/metadata.txt
```

### 4. Set Random Seeds

Always use fixed seeds in configs:
```yaml
sampling:
  random_seed: 42  # Ensures same samples every time
```

---

## Neural Network Glossary

### Training Concepts
- **Epoch**: One complete pass through the entire training dataset. If you have
2000 samples and batch size 32, one epoch = 2000/32 = 62.5 batches.

- **Batch Size**: Number of samples processed before updating model weights.
Smaller = more updates but noisier; larger = fewer updates but more stable.
Typical values: 16-128.

- **Learning Rate**: Step size for weight updates. Too high = unstable training;
too low = slow convergence. Typical values: 0.0001-0.001.

- **Loss Function**: Measures prediction error. Lower = better.
  - **MSE (Mean Squared Error)**: Standard loss for regression
  - **Log-scaled MSE**: MSE computed in log-space, handles wide value ranges (essential for j-values spanning 10+ orders of magnitude)

- **Optimizer**: Algorithm for updating weights. Adam is most common (adaptive learning rates per parameter).

### Regularization
- **Dropout**: Randomly "turns off" neurons during training to prevent overfitting.
Rate of 0.2 = 20% of neurons dropped each batch. Typical values: 0.1-0.5.

- **Early Stopping**: Stops training when validation loss stops improving.
Prevents overfitting to training data.

- **Patience**: Number of epochs to wait before stopping if no improvement.
Higher = more chances to improve. Typical values: 10-50.

### Model Architecture
- **Hidden Layers**: Layers between input and output. More layers = more capacity
to learn complex patterns but harder to train.

- **Hidden Dimensions**: Number of neurons in each layer.
[512, 256, 128, 64] = 4 hidden layers with decreasing size.

- **Activation Function**: Nonlinearity applied after each layer.
  - **ReLU**: Most common, fast, but can "die" (outputs zero forever)
  - **LeakyReLU**: Like ReLU but allows small negative values
  - **ELU**: Smooth version of ReLU
  - **GELU**: Modern smooth activation, used in transformers

- **Output Activation**: Final layer activation.
  - **None/Linear**: Unrestricted output range
  - **Softplus**: Ensures positive outputs (useful for j-values which must be ≥0)

### Data Processing
- **Normalization/Scaling**: Transforms data to similar ranges.
  - **StandardScaler**: Mean=0, std=1. Good for normally distributed data.
  - **MinMaxScaler**: Scale to [0,1]. Good for bounded data.
  - **Log scaling**: Compresses wide ranges (10⁻²⁰ to 10⁻³ → -20 to -3)

- **Train/Validation/Test Split**: Dividing data into three sets:
  - **Training (70%)**: Used to update model weights
  - **Validation (15%)**: Used to tune hyperparameters and early stopping
  - **Test (15%)**: Final evaluation, never seen during training

### Evaluation Metrics
- **R2 (R-squared)**: Coefficient of determination. 1.0 = perfect predictions,
0.0 = no better than mean. Values >0.9 are excellent for physical models.

- **MSE (Mean Squared Error)**: Average squared difference between predictions and targets. Sensitive to large errors.

- **MAE (Mean Absolute Error)**: Average absolute difference. Less sensitive to outliers than MSE.

## Best Practices

### 1. **Always Use Log-Scaled Loss** (is this true though?)
J-values range from 10⁻⁴⁰ to 10⁻³. Without log-scaling, the model only learns large values.

```python
USE_LOG_SCALED_LOSS = True
OUTPUT_SCALING = 'log'
OUTPUT_ACTIVATION = 'softplus'
```

### 2. **Start Simple, Scale Up**
- Begin with 1000 samples, MLP with [256, 128, 64]
- If R2 < 0.93, add more data first (cheaper than bigger model)
- If R2 still low, try larger model [512, 256, 128, 64]

### 3. **Monitor for Overfitting**
If training R2 >> validation R2:
- Increase dropout (0.2 → 0.3)
- Add more training data
- Use simpler model

### 4. **Latin Hypercube Sampling is Superior**
Provides better coverage with fewer samples than random sampling.

### 5. **Focus on Relevant Species**
- O2 and NO show R2=1.0 because they're insensitive to aerosols (correct!)
- Focus evaluation on tropospheric species (NO2, HCHO, O3)
- See validation plots to identify which species need attention

### 6. **Save Everything**
The training script automatically saves:
- Best model weights
- Normalization scalers (critical for inference!)
- Training history
- Predictions plots

### 7. **Verify Your Data**
Before training:
```python
# Check for issues
print(f"J-values range: {j_values.min():.2e} to {j_values.max():.2e}")
print(f"Any zeros: {(j_values == 0).any()}")
print(f"Any NaNs: {np.isnan(j_values).any()}")
```

## Troubleshooting
| Problem | Solution |
|---------|----------|
| **Loss is NaN** | (1) Check for NaN/inf in data, (2) Lower learning rate, (3) Use log-scaled loss |
| **Low R2 (<0.85)** | (1) Generate more training data, (2) Use log-scaled loss, (3) Check data quality |
| **Training R2 >> Val R2** | Overfitting! (1) Add dropout, (2) Use simpler model, (3) Get more data |
| **Loss not decreasing** | (1) Lower learning rate, (2) Check data preprocessing, (3) Try different architecture |
| **Some species have R2=1.0** | Normal for stratospheric species (O2, NO) - they're aerosol-independent |

## References
- **Fast-J**: Wild, O., et al. (2000). Fast-J: Accurate Simulation of In- and Below-Cloud Photolysis in Tropospheric Chemical Models. J. Atmos. Chem., 37, 245-282.
- **Neural Networks for Atmospheric Science**: Reichstein, M., et al. (2019). Deep learning and process understanding for data-driven Earth system science. Nature, 566, 195-204.

## Contributing
This is UNTESTED research code. If you use it, please:
1. Validate results against your own Fast-J runs
2. Report any bugs or unexpected behavior
3. Share improvements!

## License
MIT License - feel free to use and modify for your research.

## FAQ
**Q: How many samples do I need?**
A: Start with 2000 using LHS. If R2 > 0.93 on test set, you're good!

**Q: Which species should I focus on?**
A: Depends on your application. For air quality: NO2, HCHO, O3. For NPF: SO2, H2SO4 precursors.

**Q: Why is R2=1.0 for O2 and NO?**
A: I'm guessing these photolyze at far-UV wavelengths absorbed in the stratosphere.
Tropospheric aerosols don't affect them. This is physically correct!?

**Q: Can I use this for different aerosol types?**
A: Yes, but retrain with relevant parameter ranges. The model learns the specific range it was trained on.

**Q: How do I know if my model is good enough?**
A: R2 > 0.90 is generally acceptable, R2 > 0.95 is should be excellent.

---

## Theory: How Neural Networks Learn

### The Basic Idea
A neural network is essentially a complex mathematical function that transforms inputs
(in this case AOD, SSA, G, height) into outputs (j-values). The "learning" process
is finding the best parameters (weights and biases) for this function through iterative optimization.

### The Learning Process
**1. Forward Pass**
```
Input (aerosol properties) 
  → Hidden Layer 1 (weighted sum + activation)
  → Hidden Layer 2 (weighted sum + activation)
  → ...
  → Output Layer (j-values)
```

Each layer computes: `output = activation(weights × input + bias)`

**2. Compute Loss**
Compare predictions to true Fast-J values:
```python
loss = mean((log(predicted) - log(actual))²)  # Log-scaled MSE
```

**3. Backward Pass (Backpropagation)**
Calculate how much each weight contributed to the error using calculus (chain rule).
This gives the "gradient" - the direction to adjust each weight to reduce loss.

**4. Update Weights**
```python
weight_new = weight_old - learning_rate × gradient
```

This is repeated for thousands of iterations (epochs × batches) until the loss stops decreasing.

### Why Multiple Layers?
- **Single layer**: Can only learn linear relationships (j-value = a×AOD + b×SSA + ...)
- **Multiple layers**: Can learn complex nonlinear interactions (e.g.,
"when AOD is high AND SSA is low, j-values decrease exponentially")

Each hidden layer learns increasingly abstract representations:
- **Layer 1**: Basic optical properties
- **Layer 2**: Combinations of properties (absorbing vs scattering regimes)
- **Layer 3**: Complex radiative transfer effects
- **Output**: Final j-values

### Why Log-Scaling may be critical for this work
J-values range from 10-40 to 10-3. Without log-scaling:

```
Scenario 1 (BAD):
  Actual: [1e-20, 1e-4]
  Predicted: [1e-21, 1e-4]
  Loss = (1e-20 - 1e-21)² + (1e-4 - 1e-4)² ≈ 0
  → Model ignores small values!

Scenario 2 (GOOD with log-scaling):
  Actual: [-20, -4]  (after log10)
  Predicted: [-21, -4]
  Loss = (-20 - (-21))² + (-4 - (-4))² = 1
  → Model learns all scales equally!
```

### Preventing Overfitting
**Overfitting** = Model memorizes training data instead of learning general patterns.

**Signs of overfitting:**
- Training R2 = 0.99, Validation R2 = 0.82
- Model performs poorly on new aerosol conditions

**Prevention strategies:**
1. **Dropout**: Randomly ignore neurons during training → forces redundancy
2. **More training data**: Harder to memorize 5000 samples than 500
3. **Early stopping**: Stop when validation loss stops improving
4. **Simpler model**: Fewer parameters = less capacity to memorize

### The Bias-Variance Tradeoff
- **High bias (underfitting)**: Model too simple, can't capture patterns
  - Example: Linear model for nonlinear Fast-J relationship
  - Solution: Add more layers/neurons

- **High variance (overfitting)**: Model too complex, captures noise
  - Example: 10-layer network for 100 training samples
  - Solution: Add regularization (dropout), get more data, or simplify model

- **Sweet spot**: Model complexity matches problem complexity
  - For Fast-J: 3-5 hidden layers with 64-512 neurons is usually right

---

## Model Selection Guide

### MLP vs ResNet: When to Use Each
#### Multi-Layer Perceptron (MLP)
**Architecture**: Simple feedforward layers
```
Input → [Dense → Activation → Dropout] × N → Output
```

**Use MLP when:**
- You have <5000 training samples
- Input dimension is moderate (< 200 features)
- Relationship is moderately complex
- You want fast training
- You want interpretable layer-by-layer learning

**Pros:**
- Simple, well-understood
- Fast to train
- Works well for most Fast-J emulation tasks
- Easy to debug

**Cons:**
- Can have vanishing gradients with >5-6 layers
- Less stable for very deep networks

**Recommended configuration:**
```python
MODEL_TYPE = 'mlp'
HIDDEN_DIMS = [512, 256, 128, 64]  # 4 hidden layers
DROPOUT = 0.2
ACTIVATION = 'relu'
```

#### Residual Network (ResNet)
**Architecture**: Includes skip connections that bypass layers
```
Input → [Dense → Activation → Dense → Add Skip → Activation] × N → Output
```

**Use ResNet when:**
- You have >5000 training samples
- You need a very deep network (>5 layers)
- MLP performance plateaus
- You have complex interactions requiring deep reasoning

**Pros:**
- Can train very deep networks (10+ layers)
- Avoids vanishing gradients
- Better gradient flow
- Often achieves slightly better performance

**Cons:**
- More parameters → needs more data
- Slower to train
- Overkill for simple problems

**Recommended configuration:**
```python
MODEL_TYPE = 'resnet'
HIDDEN_DIM = 256  # Consistent width
N_BLOCKS = 4      # Number of residual blocks
DROPOUT = 0.2
```

### Decision Tree
```
Start here
    ↓
Do you have < 2000 samples?
    ├─ YES → Use MLP [256, 128, 64]
    └─ NO → Continue
         ↓
    Is MLP [512, 256, 128, 64] giving R2 > 0.93?
         ├─ YES → Keep MLP (don't overcomplicate!)
         └─ NO → Continue
              ↓
         Do you have > 5000 samples?
              ├─ YES → Try ResNet with 4-6 blocks
              └─ NO → Get more data first, then try ResNet
```

### Rule of Thumb (Note: depends if we train surface, column int., full 2d
**For Fast-J emulation specifically:**
- **Start**: MLP [256, 128, 64] with 1000-2000 samples
- **Standard**: MLP [512, 256, 128, 64] with 2000-5000 samples (most users stop here)
- **Advanced**: ResNet with 5000-10000 samples (only if MLP plateaus)

---

## Hyperparameter Tuning Guide
### What Are Hyperparameters?
**Parameters**: Learned from data (weights, biases)
**Hyperparameters**: Set by you before training (learning rate, batch size, etc.)

### Tuning Priority (Start at Top)
#### 1. Loss Function & Scaling (MOST IMPORTANT!)
```python
USE_LOG_SCALED_LOSS = True
OUTPUT_SCALING = 'log'
OUTPUT_ACTIVATION = 'softplus'
```
**Impact**: Can change R2 from 0.60 to 0.95!
**Why**: J-values span 10+ orders of magnitude

#### 2. Learning Rate
```python
LEARNING_RATE = 0.0001  # Start here
```

**Too high**: Loss oscillates or diverges (NaN)
**Too low**: Training is extremely slow

**How to tune:**
```python
# Try these in order:
learning_rates = [0.001, 0.0005, 0.0001, 0.00005]
# Pick the one with fastest decrease in validation loss
```

**Advanced**: Use learning rate finder
```python
LEARNING_RATE = 0.0001
USE_LR_SCHEDULER = True
LR_SCHEDULER_PATIENCE = 5
LR_SCHEDULER_FACTOR = 0.5
```

#### 3. Architecture (Hidden Dimensions)
```python
HIDDEN_DIMS = [512, 256, 128, 64]  # Start here
```

**Too small**: Underfitting (low train R2)
**Too large**: Overfitting (train R2 >> val R2)

**How to tune:**
```python
# If R2 < 0.90, try:
HIDDEN_DIMS = [512, 256, 128, 64]  # More capacity

# If overfitting, try:
HIDDEN_DIMS = [256, 128, 64]  # Less capacity
```

**Guidelines:**
- First layer: 2-4× input dimension (input=108 → start with 256-512)
- Decrease by factor of 2 each layer
- 3-5 layers is usually sufficient

#### 4. Dropout
```python
DROPOUT = 0.2  # Start here (20% of neurons dropped)
```

**How to tune:**
- Underfitting (low train R2): Reduce to 0.1 or 0
- Overfitting (train >> val R2): Increase to 0.3-0.5

#### 5. Batch Size
```python
BATCH_SIZE = 32  # Good default
```

**Smaller (16)**: More frequent updates, noisier gradients, might escape local minima
**Larger (64-128)**: More stable updates, faster per epoch, might get stuck

**How to tune:** Usually 32 is fine. Try 64 if training is unstable, or 16 if stuck in local minimum.

#### 6. Training Parameters
```python
MAX_EPOCHS = 500      # Usually stops early
PATIENCE = 20         # Stop if no improvement for 20 epochs
```

**Patience:**
- Too small (5-10): Might stop before finding minimum
- Too large (50+): Wastes time

**Rule**: Set to 10% of MAX_EPOCHS

#### 7. Data Split Ratios
```python
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15
```

**Standard**: 70/15/15 works for most cases

**Adjustments:**
- Lots of data (>10k): Use 80/10/10
- Little data (<1k): Use 60/20/20 (need more validation data)

### Systematic Tuning Process
**Step 1: Verify Data Quality**
```python
# Check j-values are positive, no NaNs
# Check AOD/SSA/G ranges are reasonable
# Plot training data distributions
```

**Step 2: Establish Baseline**
```python
# Use defaults:
HIDDEN_DIMS = [256, 128, 64]
LEARNING_RATE = 0.0001
BATCH_SIZE = 32
DROPOUT = 0.2
USE_LOG_SCALED_LOSS = True
# Train and record val R2
```

**Step 3: Tune Learning Rate**
```python
# Try [0.001, 0.0005, 0.0001, 0.00005]
# Keep architecture fixed
# Pick best validation R2
```

**Step 4: Tune Architecture**
```python
# If R2 < 0.90: Try [512, 256, 128, 64]
# If overfitting: Try [256, 128] or increase dropout
```

**Step 5: Fine-tune Dropout**
```python
# Try [0.1, 0.2, 0.3]
# Balance train vs val R2
```

**Step 6: Add Learning Rate Scheduling (Optional)**
```python
USE_LR_SCHEDULER = True
```

### Automated Hyperparameter Search (Advanced)
For systematic exploration, use tools like:

**Optuna** (recommended):
```python
import optuna

def objective(trial):
    lr = trial.suggest_float('lr', 1e-5, 1e-3, log=True)
    hidden_dim = trial.suggest_int('hidden_dim', 128, 512, step=128)
    dropout = trial.suggest_float('dropout', 0.1, 0.5)
    
    # Train model with these hyperparameters
    val_r2 = train_model(lr, hidden_dim, dropout)
    return val_r2

study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=50)
```

**Ray Tune** (for parallel search):
```python
from ray import tune

config = {
    'lr': tune.loguniform(1e-5, 1e-3),
    'hidden_dims': tune.choice([[256,128,64], [512,256,128,64]]),
    'dropout': tune.uniform(0.1, 0.5)
}

analysis = tune.run(train_model, config=config, num_samples=20)
```

### Quick Reference Table
| Symptom | Likely Cause | Solution |
|---------|--------------|----------|
| Loss = NaN | Learning rate too high | Reduce LR by 10× |
| Train R2 < 0.80 | Model too simple | Add layers/neurons |
| Train=0.99, Val=0.82 | Overfitting | Add dropout, get more data |
| Loss not decreasing | Bad initialization or LR | Lower LR, try different activation |
| Training very slow | Batch size too small | Increase to 64 |
| Unstable training | Batch size too large | Decrease to 16-32 |

### Recommended Starting Configurations
**For 1000-2000 samples:**
```python
MODEL_TYPE = 'mlp'
HIDDEN_DIMS = [256, 128, 64]
LEARNING_RATE = 0.0001
BATCH_SIZE = 32
DROPOUT = 0.2
MAX_EPOCHS = 300
PATIENCE = 20
```

**For 2000-5000 samples:**
```python
MODEL_TYPE = 'mlp'
HIDDEN_DIMS = [512, 256, 128, 64]
LEARNING_RATE = 0.0001
BATCH_SIZE = 32
DROPOUT = 0.2
MAX_EPOCHS = 500
PATIENCE = 20
```

**For 5000+ samples:**
```python
MODEL_TYPE = 'resnet'  # or keep MLP if it works
HIDDEN_DIM = 256
N_BLOCKS = 4
LEARNING_RATE = 0.00005  # Slightly lower for ResNet
BATCH_SIZE = 64
DROPOUT = 0.3
MAX_EPOCHS = 500
PATIENCE = 30
```

### Some Tips
1. **Don't tune everything at once** - Change one thing at a time
2. **Log-scaled loss is 80% of the solution** for Fast-J
3. **More data > bigger model** in most cases
4. **Early stopping is your friend** - don't overthink patience
5. **If R2 > 0.95, stop tuning** - you're done!
6. **Watch validation loss, not training loss** during tuning
7. **Use tensorboard** or similar to visualize training curves

### When to Stop Tuning
You've tuned enough when:
- Validation R2 > 0.95 for key species
- Train and validation R2 are close (< 0.05 difference)
- Model gives physically reasonable predictions
- Further tuning gives < 1% improvement

**Remember**: A model with R2 = 0.95 is already 100× faster than Fast-J and highly accurate. Spending weeks to get R2 = 0.97 is usually not worth it unless you need extreme precision!
