#!/usr/bin/env python3
"""
Fast-J Neural Network Inference
================================
Use a trained neural network to predict photolysis rates from aerosol properties.

This provides fast predictions without running the full Fast-J model.
"""

import torch
import torch.nn as nn
import numpy as np
import pickle
import matplotlib.pyplot as plt
from pathlib import Path


# =============================================================================
# MODEL ARCHITECTURE (must match training)
# =============================================================================
class FastJMLP(nn.Module):
    """Multi-Layer Perceptron - must match training architecture"""
    
    def __init__(self, input_dim, output_dim, hidden_dims=[512, 256, 128], 
                 dropout=0.2, activation='relu'):
        super(FastJMLP, self).__init__()
        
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
        
        layers.append(nn.Linear(prev_dim, output_dim))
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)


class FastJResNet(nn.Module):
    """Residual Network - must match training architecture"""
    
    def __init__(self, input_dim, output_dim, hidden_dim=256, n_blocks=3, dropout=0.2):
        super(FastJResNet, self).__init__()
        
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        self.res_blocks = nn.ModuleList([
            self._make_residual_block(hidden_dim, dropout)
            for _ in range(n_blocks)
        ])
        
        self.output_proj = nn.Linear(hidden_dim, output_dim)
    
    def _make_residual_block(self, hidden_dim, dropout):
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
        for block in self.res_blocks:
            residual = x
            x = block(x)
            x = x + residual
            x = torch.relu(x)
        x = self.output_proj(x)
        return x


# =============================================================================
# FAST-J PREDICTOR CLASS
# =============================================================================
class FastJPredictor:
    """
    Wrapper class for making predictions with trained Fast-J emulator.
    """
    
    def __init__(self, model_path='fastj_model_best.pth', 
                 scalers_path='fastj_scalers.pkl',
                 device=None):
        """
        Parameters:
        -----------
        model_path : str
            Path to saved model checkpoint
        scalers_path : str
            Path to saved scalers
        device : str or torch.device, optional
            Device to run on ('cpu', 'cuda', or None for auto-detect)
        """
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"Loading Fast-J predictor on device: {self.device}")
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Determine model architecture from checkpoint
        model_state = checkpoint['model_state_dict']
        
        # Get dimensions from first and last layer
        first_layer_key = [k for k in model_state.keys() if 'network.0.weight' in k or 'input_proj.0.weight' in k][0]
        last_layer_key = [k for k in model_state.keys() if 'weight' in k][-1]
        
        input_dim = model_state[first_layer_key].shape[1]
        output_dim = model_state[last_layer_key].shape[0]
        
        print(f"Model dimensions: {input_dim} → {output_dim}")
        
        # Determine model type (MLP vs ResNet)
        if 'network.0.weight' in model_state:
            # It's an MLP
            # Infer hidden dimensions from layer sizes
            hidden_dims = []
            for key in sorted(model_state.keys()):
                if 'weight' in key and 'network' in key:
                    layer_shape = model_state[key].shape
                    if layer_shape[0] != output_dim:  # Not the output layer
                        hidden_dims.append(layer_shape[0])
            hidden_dims = list(dict.fromkeys(hidden_dims))  # Remove duplicates
            
            self.model = FastJMLP(
                input_dim=input_dim,
                output_dim=output_dim,
                hidden_dims=hidden_dims
            )
        else:
            # It's a ResNet
            self.model = FastJResNet(
                input_dim=input_dim,
                output_dim=output_dim
            )
        
        self.model.load_state_dict(model_state)
        self.model.to(self.device)
        self.model.eval()
        
        # Load scalers
        try:
            with open(scalers_path, 'rb') as f:
                scalers = pickle.load(f)
            self.scaler_x = scalers.get('scaler_x', None)
            self.scaler_y = scalers.get('scaler_y', None)
            print(f"Scalers loaded: X={self.scaler_x is not None}, Y={self.scaler_y is not None}")
        except FileNotFoundError:
            print(f"Warning: Scalers file not found at {scalers_path}")
            self.scaler_x = None
            self.scaler_y = None
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        print("✓ Model loaded successfully")
    
    def predict(self, aod, ssa, g, height):
        """
        Predict j-values from aerosol properties.
        
        Parameters:
        -----------
        aod : array-like, shape (n_wavelengths,) or (n_samples, n_wavelengths)
            Aerosol optical depth
        ssa : array-like, shape (n_wavelengths,) or (n_samples, n_wavelengths)
            Single scattering albedo
        g : array-like, shape (n_wavelengths,) or (n_samples, n_wavelengths)
            Asymmetry parameter
        height : float or array-like, shape (n_samples,)
            Aerosol layer height in meters
        
        Returns:
        --------
        j_values : numpy.ndarray
            Predicted j-values, shape (n_samples, n_species)
        """
        # Convert inputs to numpy arrays
        aod = np.atleast_2d(aod)
        ssa = np.atleast_2d(ssa)
        g = np.atleast_2d(g)
        height = np.atleast_1d(height).reshape(-1, 1)
        
        # Check dimensions
        n_samples = len(height)
        if aod.shape[0] == 1 and n_samples > 1:
            aod = np.repeat(aod, n_samples, axis=0)
        if ssa.shape[0] == 1 and n_samples > 1:
            ssa = np.repeat(ssa, n_samples, axis=0)
        if g.shape[0] == 1 and n_samples > 1:
            g = np.repeat(g, n_samples, axis=0)
        
        # Concatenate inputs
        inputs = np.hstack([aod, ssa, g, height])
        
        # Apply input scaling if available
        if self.scaler_x is not None:
            inputs = self.scaler_x.transform(inputs)
        
        # Convert to torch tensor
        inputs_torch = torch.FloatTensor(inputs).to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(inputs_torch)
        
        # Convert back to numpy
        predictions = outputs.cpu().numpy()
        
        # Apply output scaling if available
        if self.scaler_y is not None:
            predictions = self.scaler_y.inverse_transform(predictions)
        
        return predictions
    
    def predict_single(self, aod, ssa, g, height):
        """
        Predict j-values for a single aerosol condition.
        
        Returns:
        --------
        j_values : numpy.ndarray, shape (n_species,)
        """
        predictions = self.predict(aod, ssa, g, height)
        return predictions[0]
    
    def get_speedup_factor(self, fastj_time_seconds=1.0):
        """
        Estimate speedup factor compared to Fast-J.
        
        Parameters:
        -----------
        fastj_time_seconds : float
            Time for one Fast-J run in seconds
        
        Returns:
        --------
        speedup : float
            Speedup factor (how many times faster than Fast-J)
        """
        import time
        
        # Create dummy input
        n_wl = (self.input_dim - 1) // 3
        dummy_aod = np.random.rand(n_wl)
        dummy_ssa = np.random.rand(n_wl)
        dummy_g = np.random.rand(n_wl)
        dummy_height = np.random.rand() * 5000
        
        # Time 100 predictions
        start = time.time()
        for _ in range(100):
            _ = self.predict_single(dummy_aod, dummy_ssa, dummy_g, dummy_height)
        end = time.time()
        
        avg_prediction_time = (end - start) / 100
        speedup = fastj_time_seconds / avg_prediction_time
        
        print(f"Prediction time: {avg_prediction_time*1000:.2f} ms")
        print(f"Speedup vs Fast-J: {speedup:.0f}x faster")
        
        return speedup


# =============================================================================
# COMPARISON AND VALIDATION
# =============================================================================
def compare_with_fastj(predictor, test_aod, test_ssa, test_g, test_height, 
                       true_j_values, species_names=None, plot=True):
    """
    Compare neural network predictions with actual Fast-J results.
    
    Parameters:
    -----------
    predictor : FastJPredictor
        Trained predictor
    test_aod, test_ssa, test_g : array-like
        Test aerosol properties
    test_height : array-like
        Test heights
    true_j_values : array-like
        True Fast-J j-values
    species_names : list, optional
        Names of chemical species
    plot : bool
        Whether to create comparison plots
    
    Returns:
    --------
    comparison_dict : dict
        Comparison statistics
    """
    # Make predictions
    pred_j_values = predictor.predict(test_aod, test_ssa, test_g, test_height)
    
    # Calculate errors
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
    
    r2 = r2_score(true_j_values, pred_j_values)
    mse = mean_squared_error(true_j_values, pred_j_values)
    mae = mean_absolute_error(true_j_values, pred_j_values)
    
    # Relative errors
    relative_errors = np.abs((true_j_values - pred_j_values) / (true_j_values + 1e-20))
    median_relative_error = np.median(relative_errors) * 100
    
    print("\n" + "="*60)
    print("COMPARISON WITH FAST-J")
    print("="*60)
    print(f"R²: {r2:.4f}")
    print(f"MSE: {mse:.6e}")
    print(f"MAE: {mae:.6e}")
    print(f"Median relative error: {median_relative_error:.2f}%")
    
    # Per-species errors
    n_species = pred_j_values.shape[1]
    per_species_r2 = []
    for i in range(n_species):
        species_r2 = r2_score(true_j_values[:, i], pred_j_values[:, i])
        per_species_r2.append(species_r2)
    
    print(f"\nPer-species R²:")
    print(f"  Mean: {np.mean(per_species_r2):.4f}")
    print(f"  Median: {np.median(per_species_r2):.4f}")
    print(f"  Min: {np.min(per_species_r2):.4f}")
    print(f"  Max: {np.max(per_species_r2):.4f}")
    
    # Plotting
    if plot:
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        
        # Select 6 species to plot
        n_plot = min(6, n_species)
        species_to_plot = np.linspace(0, n_species-1, n_plot, dtype=int)
        
        for idx, species_idx in enumerate(species_to_plot):
            ax = axes[idx]
            
            # Get data for this species
            true_vals = true_j_values[:, species_idx]
            pred_vals = pred_j_values[:, species_idx]
            
            # Filter out zeros for log plot
            mask = (true_vals > 0) & (pred_vals > 0)
            
            # Scatter plot
            ax.scatter(true_vals[mask], pred_vals[mask], alpha=0.5, s=20)
            
            # 1:1 line
            min_val = min(true_vals[mask].min(), pred_vals[mask].min())
            max_val = max(true_vals[mask].max(), pred_vals[mask].max())
            ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='1:1')
            
            # Calculate R² for this species
            species_r2 = r2_score(true_vals[mask], pred_vals[mask])
            
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_xlabel('Fast-J J-value', fontsize=10)
            ax.set_ylabel('NN Predicted J-value', fontsize=10)
            
            species_name = species_names[species_idx] if species_names else f'Species {species_idx}'
            ax.set_title(f'{species_name}\nR² = {species_r2:.3f}', fontsize=11, fontweight='bold')
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('fastj_nn_comparison.png', dpi=300, bbox_inches='tight')
        print("\n✓ Comparison plot saved to: fastj_nn_comparison.png")
        plt.close()
    
    return {
        'r2': r2,
        'mse': mse,
        'mae': mae,
        'median_relative_error': median_relative_error,
        'per_species_r2': per_species_r2,
        'predictions': pred_j_values,
        'true_values': true_j_values
    }


# =============================================================================
# EXAMPLE USAGE
# =============================================================================
def example_usage():
    """
    Example of how to use the trained model for inference.
    """
    print("="*60)
    print("Fast-J Neural Network - Inference Example")
    print("="*60)
    
    # Load the trained model
    predictor = FastJPredictor(
        model_path='fastj_model_best.pth',
        scalers_path='fastj_scalers.pkl'
    )
    
    # Example: predict j-values for a specific aerosol condition
    print("\n" + "-"*60)
    print("Example 1: Single Prediction")
    print("-"*60)
    
    # Define aerosol properties (27 wavelengths)
    wavelengths = np.array([187., 191., 193., 196., 202., 208., 211., 214.,
                            261., 267., 277., 295., 303., 310., 316., 333.,
                            383., 599., 973., 1267., 1448., 1767., 2039., 2309.,
                            2748., 3404., 5362.])
    
    # Example aerosol properties
    aod = np.random.rand(27) * 0.5  # AOD values 0-0.5
    ssa = np.random.rand(27) * 0.2 + 0.8  # SSA values 0.8-1.0
    g = np.random.rand(27) * 0.2 + 0.6  # G values 0.6-0.8
    height = 2500.0  # meters
    
    # Predict
    j_values = predictor.predict_single(aod, ssa, g, height)
    
    print(f"Input:")
    print(f"  AOD (550nm): {np.interp(550, wavelengths, aod):.3f}")
    print(f"  SSA (550nm): {np.interp(550, wavelengths, ssa):.3f}")
    print(f"  G (550nm): {np.interp(550, wavelengths, g):.3f}")
    print(f"  Height: {height:.0f} m")
    print(f"\nOutput shape: {j_values.shape}")
    print(f"Example j-values: {j_values[:5]}")
    
    # Example: batch prediction
    print("\n" + "-"*60)
    print("Example 2: Batch Prediction")
    print("-"*60)
    
    n_samples = 100
    aod_batch = np.random.rand(n_samples, 27) * 0.5
    ssa_batch = np.random.rand(n_samples, 27) * 0.2 + 0.8
    g_batch = np.random.rand(n_samples, 27) * 0.2 + 0.6
    height_batch = np.random.rand(n_samples) * 5000
    
    import time
    start = time.time()
    j_values_batch = predictor.predict(aod_batch, ssa_batch, g_batch, height_batch)
    end = time.time()
    
    print(f"Predicted {n_samples} samples in {(end-start)*1000:.2f} ms")
    print(f"Average per sample: {(end-start)/n_samples*1000:.2f} ms")
    print(f"Output shape: {j_values_batch.shape}")
    
    # Estimate speedup
    print("\n" + "-"*60)
    print("Performance Comparison")
    print("-"*60)
    predictor.get_speedup_factor(fastj_time_seconds=1.0)
    
    print("\n✓ Inference examples complete!")


if __name__ == '__main__':
    example_usage()
