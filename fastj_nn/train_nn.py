#!/usr/bin/env python3
"""
Fast-J Neural Network Emulator
===============================
Train a neural network to reproduce Fast-J photolysis rates from aerosol properties.

This creates a fast surrogate model that can replace expensive Fast-J calculations.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import json
import pickle
import os
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import argparse
import yaml


# =============================================================================
# DATASET CLASS
# =============================================================================
class FastJDataset(Dataset):
    """
    PyTorch Dataset for Fast-J input-output pairs.

    Inputs: AOD, SSA, G at 27 wavelengths + aerosol height
    Outputs: J-values for all species (at surface or altitude-integrated)
    """

    def __init__(self, aod_data, ssa_data, g_data, heights, j_values,
                 wavelengths=None, species_names=None, transform=None):
        """
        Parameters:
        -----------
        aod_data : array (n_samples, n_wavelengths)
        ssa_data : array (n_samples, n_wavelengths)
        g_data : array (n_samples, n_wavelengths)
        heights : array (n_samples,)
        j_values : array (n_samples, n_species) or (n_samples, n_altitudes, n_species)
        wavelengths : array, optional
        species_names : list, optional
        transform : callable, optional
        """
        self.aod_data = torch.FloatTensor(aod_data)
        self.ssa_data = torch.FloatTensor(ssa_data)
        self.g_data = torch.FloatTensor(g_data)
        self.heights = torch.FloatTensor(heights).unsqueeze(1)  # (n_samples, 1)
        self.j_values = torch.FloatTensor(j_values)

        self.wavelengths = wavelengths
        self.species_names = species_names
        self.transform = transform

        # Flatten j_values if needed (for 3D arrays)
        if self.j_values.ndim == 3:
            n_samples = self.j_values.shape[0]
            self.j_values = self.j_values.reshape(n_samples, -1)

        print("Dataset created:")
        print(f"  - Samples: {len(self)}")
        print(f"  - Input features: {self.get_input_dim()}")
        print(f"  - Output features: {self.get_output_dim()}")

    def __len__(self):
        return len(self.aod_data)

    def __getitem__(self, idx):
        # Concatenate all inputs
        inputs = torch.cat([
            self.aod_data[idx],
            self.ssa_data[idx],
            self.g_data[idx],
            self.heights[idx]
        ])

        outputs = self.j_values[idx]

        if self.transform:
            inputs = self.transform(inputs)

        return inputs, outputs

    def get_input_dim(self):
        """Return dimensionality of input features"""
        return self.aod_data.shape[1] * 3 + 1  # AOD + SSA + G + height

    def get_output_dim(self):
        """Return dimensionality of output features"""
        return self.j_values.shape[1]


# =============================================================================
# DATA LOADING AND PREPARATION
# =============================================================================
def load_training_data(output_dir='fastj_results', run_name=None,
                       conditions_file='run_conditions.json'):
    """
    Load Fast-J results and prepare for neural network training.

    Returns:
    --------
    dataset_dict : dict containing:
        - aod_data, ssa_data, g_data, heights, j_values, wavelengths, species_names
    """
    print("Loading Fast-J results for training...")

    # Find the results file
    if run_name is None:
        # Find most recent run
        result_files = []
        for ext in ['.npz', '.zarr', '.h5']:
            matches = [f for f in os.listdir(output_dir) if f.endswith(f'_results{ext}')]
            result_files.extend(matches)

        if not result_files:
            raise ValueError(f"No result files found in {output_dir}")

        result_files.sort()
        latest_file = result_files[-1]

        if latest_file.endswith('_results.npz'):
            run_name = latest_file.replace('_results.npz', '')
        elif latest_file.endswith('_results.zarr'):
            run_name = latest_file.replace('_results.zarr', '')
        elif latest_file.endswith('_results.h5'):
            run_name = latest_file.replace('_results.h5', '')

    print(f"Loading run: {run_name}")

    # Load results
    results_file = None
    for ext in ['.npz', '.zarr', '.h5']:
        candidate = os.path.join(output_dir, f"{run_name}_results{ext}")
        if os.path.exists(candidate):
            results_file = candidate
            break

    if results_file is None:
        raise ValueError(f"Results file not found for run: {run_name}")

    # Load based on format
    if results_file.endswith('.npz'):
        data = np.load(results_file)
        j_values = data['results']
        run_hashes = data.get('run_hashes', [])
    elif results_file.endswith('.zarr'):
        import dask.array as da
        j_values = da.from_zarr(results_file).compute()
        run_hashes = []
    elif results_file.endswith('.h5'):
        import h5py
        with h5py.File(results_file, 'r') as f:
            j_values = f['results'][:]
            run_hashes = [h.decode() for h in f.get('run_hashes', [])]

    print(f"Loaded j-values shape: {j_values.shape}")

    # Load metadata
    metadata_file = os.path.join(output_dir, f"{run_name}_metadata.pkl")
    with open(metadata_file, 'rb') as f:
        metadata = pickle.load(f)

    wavelengths = metadata.get('wavelengths', None)
    output_metadata = metadata.get('output_metadata', {})
    species_names = output_metadata.get('species', None)

    print(f"Output metadata: {list(output_metadata.keys())}")
    if species_names:
        print(f"Number of species: {len(species_names)}")
        print(f"Species: {species_names[:10]}...")

    # Load run conditions to get input parameters
    if not os.path.exists(conditions_file):
        raise ValueError(f"Run conditions file not found: {conditions_file}")

    with open(conditions_file, 'r') as f:
        conditions_db = json.load(f)

    print(f"Loaded {len(conditions_db)} run conditions")

    # Extract input parameters for each run
    n_runs = len(j_values)
    n_wavelengths = len(wavelengths) if wavelengths is not None else 27

    aod_data = np.zeros((n_runs, n_wavelengths))
    ssa_data = np.zeros((n_runs, n_wavelengths))
    g_data = np.zeros((n_runs, n_wavelengths))
    heights = np.zeros(n_runs)

    # Match run hashes to conditions
    valid_indices = []
    for i, run_hash in enumerate(run_hashes):
        if run_hash in conditions_db:
            conditions = conditions_db[run_hash]
            aod_data[i] = conditions['aod_values']
            ssa_data[i] = conditions['ssa_values']
            g_data[i] = conditions['g_values']
            heights[i] = conditions['height_m']
            valid_indices.append(i)
        else:
            print(f"Warning: No conditions found for hash {run_hash}")

    if len(valid_indices) < n_runs:
        print(f"Warning: Only found conditions for {len(valid_indices)}/{n_runs} runs")
        aod_data = aod_data[valid_indices]
        ssa_data = ssa_data[valid_indices]
        g_data = g_data[valid_indices]
        heights = heights[valid_indices]
        j_values = j_values[valid_indices]

    print("Final data shapes:")
    print(f"  - AOD: {aod_data.shape}")
    print(f"  - SSA: {ssa_data.shape}")
    print(f"  - G: {g_data.shape}")
    print(f"  - Heights: {heights.shape}")
    print(f"  - J-values: {j_values.shape}")

    return {
        'aod_data': aod_data,
        'ssa_data': ssa_data,
        'g_data': g_data,
        'heights': heights,
        'j_values': j_values,
        'wavelengths': wavelengths,
        'species_names': species_names,
        'metadata': metadata
    }


def create_train_val_test_split(dataset, train_ratio=0.7, val_ratio=0.15,
                                seed=42):
    """
    Split dataset into train/validation/test sets.

    Parameters:
    -----------
    dataset : FastJDataset
    train_ratio : float
    val_ratio : float
    seed : int

    Returns:
    --------
    train_dataset, val_dataset, test_dataset
    """
    torch.manual_seed(seed)

    n_total = len(dataset)
    n_train = int(train_ratio * n_total)
    n_val = int(val_ratio * n_total)
    n_test = n_total - n_train - n_val

    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [n_train, n_val, n_test]
    )

    print("\nDataset split:")
    print(f"  - Training: {len(train_dataset)} ({100*train_ratio:.1f}%)")
    print(f"  - Validation: {len(val_dataset)} ({100*val_ratio:.1f}%)")
    print(f"  - Test: {len(test_dataset)} ({100*(1-train_ratio-val_ratio):.1f}%)")

    return train_dataset, val_dataset, test_dataset


# =============================================================================
# NEURAL NETWORK ARCHITECTURES
# =============================================================================
class FastJMLP(nn.Module):
    """
    Multi-Layer Perceptron to emulate Fast-J.
    """

    def __init__(self, input_dim, output_dim, hidden_dims=[512, 256, 128],
                 dropout=0.2, activation='relu', output_activation=None):
        super(FastJMLP, self).__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim

        # Choose activation function (not sure which is best)
        if activation == 'relu':
            act_fn = nn.ReLU
        elif activation == 'leakyrelu':
            act_fn = nn.LeakyReLU
        elif activation == 'elu':
            act_fn = nn.ELU
        elif activation == 'gelu':
            act_fn = nn.GELU
        else:
            act_fn = nn.ReLU

        # Build layers
        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                act_fn(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim

        # Output layer
        layers.append(nn.Linear(prev_dim, output_dim))

        self.network = nn.Sequential(*layers)

        # Optional output activation (this hopefullt ensures positive values
        # with log loss)
        self.output_activation = output_activation
        if output_activation == 'softplus':
            self.output_act = nn.Softplus()
        elif output_activation == 'relu':
            self.output_act = nn.ReLU()
        else:
            self.output_act = None

        print("FastJMLP created:")
        print(f"  - Input dim: {input_dim}")
        print(f"  - Hidden dims: {hidden_dims}")
        print(f"  - Output dim: {output_dim}")
        print(f"  - Output activation: {output_activation if output_activation else 'None (linear)'}")
        print(f"  - Total parameters: {sum(p.numel() for p in self.parameters()):,}")

    def forward(self, x):
        x = self.network(x)
        if self.output_act is not None:
            x = self.output_act(x)
        return x


class FastJResNet(nn.Module):
    """
    Residual Network for Fast-J emulation (with skip connections?).
    """

    def __init__(self, input_dim, output_dim, hidden_dim=256, n_blocks=3, dropout=0.2):
        super(FastJResNet, self).__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim

        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # Residual blocks
        self.res_blocks = nn.ModuleList([
            self._make_residual_block(hidden_dim, dropout)
            for _ in range(n_blocks)
        ])

        # Output projection
        self.output_proj = nn.Linear(hidden_dim, output_dim)

        print("FastJResNet created:")
        print(f"  - Input dim: {input_dim}")
        print(f"  - Hidden dim: {hidden_dim}")
        print(f"  - Residual blocks: {n_blocks}")
        print(f"  - Output dim: {output_dim}")
        print(f"  - Total parameters: {sum(p.numel() for p in self.parameters()):,}")

    def _make_residual_block(self, hidden_dim, dropout):
        """Create a residual block with skip connection"""
        return nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim)
        )

    def forward(self, x):
        x = self.input_proj(x)

        # Apply residual blocks
        for block in self.res_blocks:
            residual = x
            x = block(x)
            x = x + residual  # Skip connection
            x = torch.relu(x)

        x = self.output_proj(x)
        return x


# =============================================================================
# TRAINING FUNCTIONS
# =============================================================================
class LogScaledMSELoss(nn.Module):
    """
    MSE loss on log-scaled predictions - better for j-values spanning many orders of magnitude.
    Handles negative predictions by clipping to small positive values.
    """
    def __init__(self, epsilon=1e-20):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, pred, target):
        # Ensure predictions are positive (critical for log!)
        pred_positive = torch.clamp(pred, min=self.epsilon)
        target_positive = torch.clamp(target, min=self.epsilon)

        # Take log10
        pred_log = torch.log10(pred_positive)
        target_log = torch.log10(target_positive)

        return nn.functional.mse_loss(pred_log, target_log)


def train_epoch(model, train_loader, optimizer, criterion, device, scaler_y=None):
    """Train for one epoch"""
    print("  [DEBUG] Starting training epoch...")
    model.train()
    total_loss = 0
    batch_count = 0

    for inputs, targets in train_loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        # Forward pass
        optimizer.zero_grad()
        outputs = model(inputs)

        # Debug: Check for issues on first batch
        if batch_count == 0:
            print("  [DEBUG] First training batch:")
            print(f"    Inputs: shape={inputs.shape}, range=[{inputs.min():.3f}, {inputs.max():.3f}]")
            print(f"    Outputs: shape={outputs.shape}, range=[{outputs.min():.3e}, {outputs.max():.3e}]")
            print(f"    Targets: shape={targets.shape}, range=[{targets.min():.3e}, {targets.max():.3e}]")

            if torch.isnan(outputs).any():
                print("  [ERROR] NaN in model outputs!")
                return None
            if (outputs <= 0).any():
                n_nonpos = (outputs <= 0).sum().item()
                print(f"  [WARNING] {n_nonpos} non-positive outputs (min: {outputs.min():.3e})")

        # Compute loss
        loss = criterion(outputs, targets)

        # Debug: Check loss on first batch
        if batch_count == 0:
            print(f"    Loss: {loss.item():.6f}")
            if torch.isnan(loss) or torch.isinf(loss):
                print("  [ERROR] Training loss is NaN/Inf!")
                return None

        # Backward pass
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        batch_count += 1

    avg_loss = total_loss / len(train_loader)
    print(f"  [DEBUG] Training complete: avg_loss={avg_loss:.6f}")
    return avg_loss


def validate(model, val_loader, criterion, device, scaler_y=None):
    """Validate the model"""
    print("  [DEBUG] Starting validation...")
    model.eval()
    total_loss = 0
    batch_count = 0

    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            outputs = model(inputs)

            # Debug: Check for issues on first batch
            if batch_count == 0:
                print("  [DEBUG] First validation batch:")
                print(f"    Inputs: shape={inputs.shape}, range=[{inputs.min():.3f}, {inputs.max():.3f}]")
                print(f"    Outputs: shape={outputs.shape}, range=[{outputs.min():.3e}, {outputs.max():.3e}]")
                print(f"    Targets: shape={targets.shape}, range=[{targets.min():.3e}, {targets.max():.3e}]")

                if torch.isnan(outputs).any():
                    print("  [ERROR] NaN in validation outputs!")
                    return None
                if (outputs <= 0).any():
                    n_nonpos = (outputs <= 0).sum().item()
                    print(f"  [WARNING] {n_nonpos} non-positive outputs (min: {outputs.min():.3e})")
                if (targets <= 0).any():
                    n_nonpos = (targets <= 0).sum().item()
                    print(f"  [WARNING] {n_nonpos} non-positive targets (min: {targets.min():.3e})")

            # Compute loss
            loss = criterion(outputs, targets)

            # Check loss
            if batch_count == 0:
                print(f"    Loss: {loss.item():.6f}")
                if torch.isnan(loss) or torch.isinf(loss):
                    print("  [ERROR] Validation loss is NaN/Inf!")
                    return None

            total_loss += loss.item()
            batch_count += 1

    avg_loss = total_loss / len(val_loader)
    print(f"  [DEBUG] Validation complete: avg_loss={avg_loss:.6f}")
    return avg_loss


def train_model(model, train_loader, val_loader, optimizer, criterion,
                n_epochs=100, device='cpu', save_path='fastj_model.pth',
                patience=15, scaler_y=None):
    """
    Train the model with early stopping.
    """
    print(f"\nTraining on device: {device}")
    print(f"Total epochs: {n_epochs}")
    print(f"Early stopping patience: {patience}")
    print(f"Learning rate: {optimizer.param_groups[0]['lr']}")
    print(f"Batch size: {len(next(iter(train_loader))[0])}")
    print(f"Number of training batches: {len(train_loader)}")
    print(f"Number of validation batches: {len(val_loader)}\n")

    model = model.to(device)

    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    patience_counter = 0

    for epoch in range(n_epochs):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, scaler_y)
        val_loss = validate(model, val_loader, criterion, device, scaler_y)

        # Handle potential None or NaN values
        if train_loss is None or np.isnan(train_loss):
            print(f"Epoch {epoch+1}/{n_epochs} - Train Loss: NaN - stopping training")
            break
        if val_loss is None or np.isnan(val_loss):
            print(f"Epoch {epoch+1}/{n_epochs} - Val Loss: NaN - stopping training")
            break

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        print(f"Epoch {epoch+1}/{n_epochs} - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # Save best model
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
            }, save_path)
            print(f"  → Model saved (best val loss: {best_val_loss:.6f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping at epoch {epoch+1}")
                break

    print("\nTraining complete!")
    print(f"Best validation loss: {best_val_loss:.6f}")

    return train_losses, val_losses


# =============================================================================
# EVALUATION FUNCTIONS
# =============================================================================
def evaluate_model(model, test_loader, device, scaler_y=None, species_names=None):
    """
    Comprehensive evaluation of the trained model.
    """
    model.eval()
    model = model.to(device)
    
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            
            all_predictions.append(outputs.cpu().numpy())
            all_targets.append(targets.cpu().numpy())
    
    predictions = np.vstack(all_predictions)
    targets = np.vstack(all_targets)
    
    # Inverse transform if scaler used
    if scaler_y is not None:
        predictions = scaler_y.inverse_transform(predictions)
        targets = scaler_y.inverse_transform(targets)
    
    # Calculate metrics
    mse = mean_squared_error(targets, predictions)
    mae = mean_absolute_error(targets, predictions)
    r2 = r2_score(targets, predictions)
    
    # Log-scaled metrics (better for values spanning orders of magnitude)
    # Avoid log(0) by filtering
    mask = (targets > 1e-30) & (predictions > 1e-30)
    log_targets = np.log10(targets[mask])
    log_predictions = np.log10(predictions[mask])
    
    log_r2 = r2_score(log_targets, log_predictions)
    log_mae = mean_absolute_error(log_targets, log_predictions)
    
    # Relative error (percentage)
    relative_errors = np.abs((targets - predictions) / (targets + 1e-30))
    median_relative_error = np.median(relative_errors) * 100
    mean_relative_error = np.mean(relative_errors[relative_errors < 10]) * 100  # Cap at 1000%
    
    # Per-species metrics
    n_species = predictions.shape[1]
    per_species_r2 = []
    per_species_mape = []
    
    for i in range(n_species):
        species_r2 = r2_score(targets[:, i], predictions[:, i])
        per_species_r2.append(species_r2)
        
        # Mean Absolute Percentage Error (avoid division by zero)
        mask = targets[:, i] > 1e-20
        if mask.sum() > 0:
            mape = np.mean(np.abs((targets[mask, i] - predictions[mask, i]) / targets[mask, i])) * 100
            per_species_mape.append(mape)
        else:
            per_species_mape.append(np.nan)
    
    print("\n" + "="*60)
    print("MODEL EVALUATION RESULTS")
    print("="*60)
    print(f"Overall Metrics (Linear Scale):")
    print(f"  - MSE: {mse:.6e}")
    print(f"  - MAE: {mae:.6e}")
    print(f"  - R2: {r2:.4f}")
    print(f"\nOverall Metrics (Log Scale - More Meaningful!):")
    print(f"  - Log R2: {log_r2:.4f}  ← Better metric for j-values")
    print(f"  - Log MAE: {log_mae:.4f} orders of magnitude")
    print(f"\nRelative Errors:")
    print(f"  - Median relative error: {median_relative_error:.1f}%")
    print(f"  - Mean relative error: {mean_relative_error:.1f}%")
    print(f"\nPer-Species Performance:")
    print(f"  - Mean R2: {np.mean(per_species_r2):.4f}")
    print(f"  - Median R2: {np.median(per_species_r2):.4f}")
    print(f"  - Min R2: {np.min(per_species_r2):.4f}")
    print(f"  - Max R2: {np.max(per_species_r2):.4f}")
    
    if species_names and len(species_names) == n_species:
        # Show worst performing species
        worst_indices = np.argsort(per_species_r2)[:5]
        print(f"\nWorst performing species (by R2):")
        for idx in worst_indices:
            print(f"  - {species_names[idx]}: R2 = {per_species_r2[idx]:.4f}")
        
        # Show best performing species
        best_indices = np.argsort(per_species_r2)[-5:][::-1]
        print(f"\nBest performing species (by R2):")
        for idx in best_indices:
            print(f"  - {species_names[idx]}: R2 = {per_species_r2[idx]:.4f}")
    
    return {
        'predictions': predictions,
        'targets': targets,
        'mse': mse,
        'mae': mae,
        'r2': r2,
        'log_r2': log_r2,
        'log_mae': log_mae,
        'median_relative_error': median_relative_error,
        'mean_relative_error': mean_relative_error,
        'per_species_r2': per_species_r2,
        'per_species_mape': per_species_mape
    }


def plot_training_history(train_losses, val_losses, save_path='training_history.png'):
    """Plot training and validation loss curves"""
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Training Loss', linewidth=2)
    plt.plot(val_losses, label='Validation Loss', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Training History', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Training history plot saved to: {save_path}")
    plt.close()


def plot_predictions_vs_actual(predictions, targets, species_names=None,
                               n_species_to_plot=6, save_path='predictions.png'):
    """Plot predicted vs actual j-values for selected species"""
    n_species = min(n_species_to_plot, predictions.shape[1])
    n_cols = 3
    n_rows = (n_species + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
    axes = axes.flatten() if n_species > 1 else [axes]

    for i in range(n_species):
        ax = axes[i]

        # Log-log scatter plot
        mask = (targets[:, i] > 0) & (predictions[:, i] > 0)
        ax.scatter(targets[mask, i], predictions[mask, i], alpha=0.3, s=10)

        # 1:1 line
        min_val = min(targets[mask, i].min(), predictions[mask, i].min())
        max_val = max(targets[mask, i].max(), predictions[mask, i].max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='1:1 line')

        # Calculate R2
        r2 = r2_score(targets[mask, i], predictions[mask, i])

        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('Actual J-value', fontsize=10)
        ax.set_ylabel('Predicted J-value', fontsize=10)

        species_name = species_names[i] if species_names and i < len(species_names) else f'Species {i}'
        ax.set_title(f'{species_name}\nR2 = {r2:.3f}', fontsize=11, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    # Hide unused subplots
    for i in range(n_species, len(axes)):
        axes[i].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Predictions plot saved to: {save_path}")
    plt.close()


def load_config(config_path):
    """load config yaml file"""
    with open(config_path) as f:
        return yaml.safe_load(f)


def get_config():
    """get configuration from config file"""
    parser = argparse.ArgumentParser(
        description='Train Fast-J neaural network'
    )

    parser.add_argument('--config', type=str, default=None,
                        help='Path to yaml config file')
    # Quick override options (most commonly changed)
    parser.add_argument('--run-name', type=str, default=None,
                        help='Name of training data run to use')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Maximum number of epochs')
    parser.add_argument('--lr', type=float, default=None,
                        help='Learning rate')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='Batch size')

    args = parser.parse_args()

    # Load config file or use defaults
    if args.config:
        config = load_config(args.config)
    else:
        # Default configuration
        config = {
            'data': {
                'output_dir': 'training_data',
                'run_name': 'default_training'
            },
            'model': {
                'type': 'mlp',
                'hidden_dims': [512, 256, 128, 64],
                'dropout': 0.2,
                'activation': 'relu',
                'output_activation': 'softplus'
            },
            'training': {
                'batch_size': 32,
                'learning_rate': 0.0001,
                'max_epochs': 500,
                'patience': 20
            },
            'loss': {
                'use_log_scaled': True
            },
            'data_processing': {
                'input_scaling': 'standard',
                'output_scaling': 'log',
                'train_ratio': 0.7,
                'val_ratio': 0.15
            },
            'optimizer': {
                'use_scheduler': True,
                'scheduler_patience': 5,
                'scheduler_factor': 0.5
            },
            'output': {
                'model_save_path': 'fastj_model_best.pth',
                'scalers_save_path': 'fastj_scalers.pkl',
                'save_training_history': True,
                'save_predictions_plot': True
            }
        }

    # CLI args override config file
    if args.run_name:
        config['data']['run_name'] = args.run_name
    if args.epochs:
        config['training']['max_epochs'] = args.epochs
    if args.lr:
        config['training']['learning_rate'] = args.lr
    if args.batch_size:
        config['training']['batch_size'] = args.batch_size

    return config


# =============================================================================
# MAIN TRAINING PIPELINE
# =============================================================================
def main():
    """
    Main training pipeline for Fast-J NN.
    """
    print("="*60)
    print("Fast-J Neural Network - Training Pipeline")
    print("="*60)

    # =========================================================================
    # LOAD CONFIGURATION
    # =========================================================================
    config = get_config()

    print("\nConfiguration:")
    print(f"  Data run: {config['data']['run_name']}")
    print(f"  Model type: {config['model']['type']}")
    print(f"  Hidden dims: {config['model']['hidden_dims']}")
    print(f"  Learning rate: {config['training']['learning_rate']}")
    print(f"  Batch size: {config['training']['batch_size']}")
    print(f"  Max epochs: {config['training']['max_epochs']}")
    print(f"  Input scaling: {config['data_processing']['input_scaling']}")
    print(f"  Output scaling: {config['data_processing']['output_scaling']}")

    # =========================================================================
    # LOAD DATA
    # =========================================================================
    print("\n" + "-"*60)
    print("LOADING DATA")
    print("-"*60)

    data_dict = load_training_data(
        output_dir=config['data']['output_dir'],
        run_name=config['data']['run_name']
    )

    print(f"  AOD shape: {data_dict['aod_data'].shape}")
    print(f"  J-values shape: {data_dict['j_values'].shape}")
    print(f"  Number of species: {len(data_dict['species_names'])}")

    # =========================================================================
    # SETUP SCALING
    # =========================================================================
    print("\n" + "-"*60)
    print("SETTING UP DATA SCALING")
    print("-"*60)

    # Input scaling
    input_scaling = config['data_processing']['input_scaling']
    if input_scaling == 'standard':
        from sklearn.preprocessing import StandardScaler
        scaler_x = StandardScaler()
        print("  Input scaling: StandardScaler (mean=0, std=1)")
    elif input_scaling == 'minmax':
        from sklearn.preprocessing import MinMaxScaler
        scaler_x = MinMaxScaler()
        print("  Input scaling: MinMaxScaler (range [0,1])")
    elif input_scaling in [None, 'none', 'None']:
        scaler_x = None
        print("  Input scaling: None")
    else:
        raise ValueError(f"Unknown input_scaling: {input_scaling}")

    # Output scaling
    output_scaling = config['data_processing']['output_scaling']
    use_log_transform = False

    if output_scaling == 'log':
        from sklearn.preprocessing import StandardScaler
        scaler_y = StandardScaler()
        use_log_transform = True
        print("  Output scaling: Log transform + StandardScaler")
        # Ensure all j-values are positive for log transform
        print("  Checking j-values for log scaling...")
        min_jval = data_dict['j_values'].min()
        if min_jval <= 0:
            print(f"    ⚠️  Found non-positive j-values (min: {min_jval:.2e})")
            print("    Clipping to minimum value of 1e-30...")
            data_dict['j_values'] = np.maximum(data_dict['j_values'], 1e-30)
        print("    All j-values positive")
    elif output_scaling == 'standard':
        from sklearn.preprocessing import StandardScaler
        scaler_y = StandardScaler()
        print("  Output scaling: StandardScaler (mean=0, std=1)")
    elif output_scaling == 'minmax':
        from sklearn.preprocessing import MinMaxScaler
        scaler_y = MinMaxScaler()
        print("  Output scaling: MinMaxScaler (range [0,1])")
    elif output_scaling in [None, 'none', 'None']:
        scaler_y = None
        print("  Output scaling: None")
    else:
        raise ValueError(f"Unknown output_scaling: {output_scaling}")

    # Save scalers
    scalers_save_path = config['output']['scalers_save_path']
    if scaler_x or scaler_y:
        with open(scalers_save_path, 'wb') as f:
            pickle.dump({
                'scaler_x': scaler_x,
                'scaler_y': scaler_y,
                'use_log_transform': use_log_transform
            }, f)
        print(f"  Scalers saved to: {scalers_save_path}")

    # =========================================================================
    # CREATE DATASET AND DATALOADERS
    # =========================================================================
    print("\n" + "-"*60)
    print("CREATING DATASET")
    print("-"*60)

    dataset = FastJDataset(
        aod_data=data_dict['aod_data'],
        ssa_data=data_dict['ssa_data'],
        g_data=data_dict['g_data'],
        heights=data_dict['heights'],
        j_values=data_dict['j_values'],
        wavelengths=data_dict['wavelengths'],
        species_names=data_dict['species_names']
    )

    # Split dataset
    train_dataset, val_dataset, test_dataset = create_train_val_test_split(
        dataset,
        train_ratio=config['data_processing']['train_ratio'],
        val_ratio=config['data_processing']['val_ratio']
    )

    # Create dataloaders
    batch_size = config['training']['batch_size']
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    print(f"\n  Training samples: {len(train_dataset)}")
    print(f"  Validation samples: {len(val_dataset)}")
    print(f"  Test samples: {len(test_dataset)}")

    # =========================================================================
    # CREATE MODEL
    # =========================================================================
    print("\n" + "-"*60)
    print("CREATING MODEL")
    print("-"*60)

    input_dim = dataset.get_input_dim()
    output_dim = dataset.get_output_dim()

    if config['model']['type'] == 'mlp':
        model = FastJMLP(
            input_dim=input_dim,
            output_dim=output_dim,
            hidden_dims=config['model']['hidden_dims'],
            dropout=config['model']['dropout'],
            activation=config['model']['activation'],
            output_activation=config['model']['output_activation']
        )
    elif config['model']['type'] == 'resnet':
        model = FastJResNet(
            input_dim=input_dim,
            output_dim=output_dim,
            hidden_dim=config['model']['hidden_dims'][0],
            n_blocks=len(config['model']['hidden_dims']),
            dropout=config['model']['dropout']
        )
    else:
        raise ValueError(f"Unknown model type: {config['model']['type']}")

    print(f"  Model: {model.__class__.__name__}")
    print(f"  Input dim: {input_dim}")
    print(f"  Output dim: {output_dim}")
    print(f"  Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    # =========================================================================
    # SETUP TRAINING
    # =========================================================================
    print("\n" + "-"*60)
    print("SETTING UP TRAINING")
    print("-"*60)

    # Loss function
    if config['loss']['use_log_scaled']:
        criterion = LogScaledMSELoss()
        print("  Loss function: Log-scaled MSE")
    else:
        criterion = nn.MSELoss()
        print("  Loss function: Standard MSE")

    # Optimizer
    learning_rate = config['training']['learning_rate']
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    print(f"  Optimizer: Adam (lr={learning_rate})")

    # Learning rate scheduler (optional)
    scheduler = None
    if config['optimizer'].get('use_scheduler', False):
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            patience=config['optimizer'].get('scheduler_patience', 5),
            factor=config['optimizer'].get('scheduler_factor', 0.5),
            verbose=True
        )
        print("  LR Scheduler: ReduceLROnPlateau")

    # =========================================================================
    # TRAIN MODEL
    # =========================================================================
    print("\n" + "-"*60)
    print("TRAINING MODEL")
    print("-"*60)

    best_val_loss = float('inf')
    patience_counter = 0
    patience = config['training']['patience']
    max_epochs = config['training']['max_epochs']
    model_save_path = config['output']['model_save_path']

    train_losses = []
    val_losses = []

    for epoch in range(max_epochs):
        # Training
        model.train()
        train_loss = 0.0
        for inputs, targets in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, targets in val_loader:
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item()
        val_loss /= len(val_loader)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        # Learning rate scheduling
        if scheduler:
            scheduler.step(val_loss)

        # Print progress
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1}/{max_epochs} - "
                  f"Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f}")

        # Early stopping and model saving
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), model_save_path)
            if (epoch + 1) % 10 == 0:
                print(f"    New best model saved (val_loss: {val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\n  Early stopping triggered at epoch {epoch+1}")
                print(f"  Best validation loss: {best_val_loss:.4f}")
                break

    print("\nTraining complete")
    print(f"Best model saved to: {model_save_path}")

    # =========================================================================
    # EVALUATE ON TEST SET
    # =========================================================================
    print("\n" + "-"*60)
    print("EVALUATING ON TEST SET")
    print("-"*60)

    # Load best model
    model.load_state_dict(torch.load(model_save_path))
    model.eval()

    # Collect predictions
    all_predictions = []
    all_targets = []

    with torch.no_grad():
        for inputs, targets in test_loader:
            outputs = model(inputs)
            all_predictions.append(outputs.numpy())
            all_targets.append(targets.numpy())

    predictions = np.vstack(all_predictions)
    targets = np.vstack(all_targets)

    # Calculate overall R2
    from sklearn.metrics import r2_score
    overall_r2 = r2_score(targets.flatten(), predictions.flatten())
    print(f"\n  Overall Test R2: {overall_r2:.4f}")

    # Per-species R2
    print("\n  Per-species R2 (first 10):")
    species_names = data_dict['species_names']
    for i in range(min(10, targets.shape[1])):
        species_r2 = r2_score(targets[:, i], predictions[:, i])
        species_name = species_names[i] if i < len(species_names) else f"Species {i}"
        print(f"    {species_name}: {species_r2:.4f}")

    # =========================================================================
    # SAVE OUTPUTS
    # =========================================================================
    if config['output'].get('save_training_history', True):
        print("\n" + "-"*60)
        print("SAVING OUTPUTS")
        print("-"*60)

        # Training history plot
        plt.figure(figsize=(10, 6))
        plt.plot(train_losses, label='Train Loss', alpha=0.7)
        plt.plot(val_losses, label='Validation Loss', alpha=0.7)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training History')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300)
        print("  Training history saved to: training_history.png")
        plt.close()

    if config['output'].get('save_predictions_plot', True):
        # Predictions plot
        plot_predictions_vs_actual(
            predictions, targets,
            species_names=species_names,
            n_species_to_plot=min(9, targets.shape[1]),
            save_path='predictions.png'
        )
        print("  Predictions plot saved to: predictions.png")

    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)


if __name__ == '__main__':
    main()
