#!/usr/bin/env python3
"""
Generate Training Data for Fast-J Neural Network
================================================
Create systematic and (hopefully) physically realistic parameter space
sampling to optimize neural network training.

Uses Latin Hypercube Sampling (LHS) or grid sampling to ensure complete
coverage of physically reasonable aerosol property ranges.
"""

import numpy as np
from scipy.stats import qmc
import matplotlib.pyplot as plt
from pathlib import Path
import yaml
import argparse

# Updated import paths
# sys.path.insert(0, str(Path(__file__).parent.parent))
# parent_dir = Path(__file__).resolve().parent.parent
# if str(parent_dir) not in sys.path():
#     sys.path.insert(0, str(parent_dir))

# Import utilities from multiRunFastJ
from .multiRunFastJ import (
    write_JX_scatFile,
    write_CTM_GrdCld,
    run_fastj_single,
    read_fastj_output,
    extract_output_arrays,
    save_results,
    load_checkpoint_file,
    save_checkpoint,
    enhanced_generate_run_hash
)


# =============================================================================
# PARAMETER SPACE DEFINITION
# =============================================================================
class AerosolParameterSpace:
    """
    Define physically reasonable ranges for aerosol optical properties.
    """

    def __init__(self, aod_range=(0.05, 2.0), ssa_range=(0.70, 0.99),
                 g_range=(0.50, 0.85), height_range=(500, 5000)):
        """
        Parameters:
        -----------
        aod_range : tuple
            (min, max) Aerosol Optical Depth at 550nm
        ssa_range : tuple
            (min, max) Single Scattering Albedo
        g_range : tuple
            (min, max) Asymmetry parameter
        height_range : tuple
            (min, max) Aerosol layer height in meters
        """
        self.aod_range = aod_range
        self.ssa_range = ssa_range
        self.g_range = g_range
        self.height_range = height_range

        # Standard Fast-J wavelengths (nm)
        self.wavelengths = np.array([
            187.0, 191.0, 193.0, 196.0, 202.0, 208.0, 211.0, 214.0,
            261.0, 267.0, 277.0, 295.0, 303.0, 310.0, 316.0, 333.0,
            383.0, 599.0, 973.0, 1267.0, 1448.0, 1767.0, 2039.0, 2309.0,
            2748.0, 3404.0, 5362.0
        ])

        print("Aerosol Parameter Space Defined:")
        print(f"  AOD (550nm): {aod_range[0]:.2f} - {aod_range[1]:.2f}")
        print(f"  SSA:         {ssa_range[0]:.2f} - {ssa_range[1]:.2f}")
        print(f"  G:           {g_range[0]:.2f} - {g_range[1]:.2f}")
        print(f"  Height (m):  {height_range[0]:.0f} - {height_range[1]:.0f}")

    def scale_aod_to_wavelengths(self, aod_550, angstrom_exponent=1.3):
        """
        Scale AOD at 550nm to all Fast-J wavelengths using Angstrom exponent.

        Parameters:
        -----------
        aod_550 : float
            AOD at 550 nm
        angstrom_exponent : float
            Angstrom exponent (typical: 0.5-2.0, urban ~1.3)

        Returns:
        --------
        aod_spectrum : array (n_wavelengths,)
            AOD at all Fast-J wavelengths
        """
        aod_spectrum = aod_550 * (550.0 / self.wavelengths) ** angstrom_exponent
        return aod_spectrum

    def create_aerosol_spectrum(self, aod_550, ssa_mean, g_mean,
                                spectral_variation=0.1):
        """
        Create realistic spectral variation for SSA and G parameters.

        Parameters:
        -----------
        aod_550 : float
            AOD at 550 nm
        ssa_mean : float
            Mean SSA value
        g_mean : float
            Mean asymmetry parameter
        spectral_variation : float
            Amount of spectral variation (0-1)

        Returns:
        --------
        aod_spectrum : array
        ssa_spectrum : array
        g_spectrum : array
        """
        # n_wl = len(self.wavelengths)

        # AOD with Angstrom scaling
        aod_spectrum = self.scale_aod_to_wavelengths(aod_550)

        # SSA with slight spectral dependence (typically increases with wavelength)
        # For absorbing aerosols, SSA increases with wavelength
        # For scattering aerosols, SSA is relatively flat
        ssa_gradient = spectral_variation * (1.0 - ssa_mean) * 0.2  # Subtle variation
        ssa_spectrum = ssa_mean + ssa_gradient * (self.wavelengths - 550) / 5000
        ssa_spectrum = np.clip(ssa_spectrum, self.ssa_range[0], self.ssa_range[1])

        # G parameter with slight spectral dependence (typically decreases with wavelength)
        g_gradient = spectral_variation * 0.15
        g_spectrum = g_mean - g_gradient * (self.wavelengths - 550) / 5000
        g_spectrum = np.clip(g_spectrum, self.g_range[0], self.g_range[1])

        return aod_spectrum, ssa_spectrum, g_spectrum


# =============================================================================
# SAMPLING STRATEGIES
# =============================================================================
def latin_hypercube_sampling(param_space, n_samples, seed=42):
    """
    Generate samples using Latin Hypercube Sampling (LHS).

    LHS provides excellent space-filling properties with fewer samples.

    Parameters:
    -----------
    param_space : AerosolParameterSpace
        Parameter space definition
    n_samples : int
        Number of samples to generate
    seed : int
        Random seed for reproducibility

    Returns:
    --------
    samples : dict
        Dictionary containing aod, ssa, g, height arrays
    """
    print(f"\nGenerating {n_samples} samples using Latin Hypercube Sampling...")

    # Create LHS sampler (4 dimensions: AOD, SSA, G, height)
    sampler = qmc.LatinHypercube(d=4, seed=seed)

    # Generate samples in [0, 1]^4
    lhs_samples = sampler.random(n=n_samples)

    # Scale to parameter ranges (at 550nm for AOD)
    aod_550_samples = qmc.scale(
        lhs_samples[:, 0:1],
        param_space.aod_range[0],
        param_space.aod_range[1]
    ).flatten()

    ssa_samples = qmc.scale(
        lhs_samples[:, 1:2],
        param_space.ssa_range[0],
        param_space.ssa_range[1]
    ).flatten()

    g_samples = qmc.scale(
        lhs_samples[:, 2:3],
        param_space.g_range[0],
        param_space.g_range[1]
    ).flatten()

    height_samples = qmc.scale(
        lhs_samples[:, 3:4],
        param_space.height_range[0],
        param_space.height_range[1]
    ).flatten()

    # Create full wavelength spectra
    n_wl = len(param_space.wavelengths)
    aod_data = np.zeros((n_samples, n_wl))
    ssa_data = np.zeros((n_samples, n_wl))
    g_data = np.zeros((n_samples, n_wl))

    for i in range(n_samples):
        aod_spec, ssa_spec, g_spec = param_space.create_aerosol_spectrum(
            aod_550_samples[i],
            ssa_samples[i],
            g_samples[i],
            spectral_variation=0.1
        )
        aod_data[i] = aod_spec
        ssa_data[i] = ssa_spec
        g_data[i] = g_spec

    print("Latin Hypercube Sampling complete")

    return {
        'aod': aod_data,
        'ssa': ssa_data,
        'g': g_data,
        'height': height_samples,
        'wavelengths': param_space.wavelengths
    }


def uniform_random_sampling(param_space, n_samples, seed=42):
    """
    Generate samples using uniform random sampling.

    Simple but may require more samples for complete coverage.

    Parameters:
    -----------
    param_space : AerosolParameterSpace
    n_samples : int
    seed : int

    Returns:
    --------
    samples : dict
    """
    print(f"\nGenerating {n_samples} samples using Uniform Random Sampling...")

    np.random.seed(seed)

    # Generate random samples
    aod_550_samples = np.random.uniform(
        param_space.aod_range[0],
        param_space.aod_range[1],
        n_samples
    )

    ssa_samples = np.random.uniform(
        param_space.ssa_range[0],
        param_space.ssa_range[1],
        n_samples
    )

    g_samples = np.random.uniform(
        param_space.g_range[0],
        param_space.g_range[1],
        n_samples
    )

    height_samples = np.random.uniform(
        param_space.height_range[0],
        param_space.height_range[1],
        n_samples
    )

    # Create full wavelength spectra
    n_wl = len(param_space.wavelengths)
    aod_data = np.zeros((n_samples, n_wl))
    ssa_data = np.zeros((n_samples, n_wl))
    g_data = np.zeros((n_samples, n_wl))

    for i in range(n_samples):
        aod_spec, ssa_spec, g_spec = param_space.create_aerosol_spectrum(
            aod_550_samples[i],
            ssa_samples[i],
            g_samples[i],
            spectral_variation=0.1
        )
        aod_data[i] = aod_spec
        ssa_data[i] = ssa_spec
        g_data[i] = g_spec

    print("Uniform Random Sampling complete")

    return {
        'aod': aod_data,
        'ssa': ssa_data,
        'g': g_data,
        'height': height_samples,
        'wavelengths': param_space.wavelengths
    }


def grid_sampling(param_space, n_per_dimension, seed=42):
    """
    Generate samples using regular grid sampling.

    Provides systematic coverage but requires many samples (n^4).

    Parameters:
    -----------
    param_space : AerosolParameterSpace
    n_per_dimension : int or dict
        Number of samples per dimension. If int, uses same for all.
        If dict, keys should be 'aod', 'ssa', 'g', 'height'
    seed : int

    Returns:
    --------
    samples : dict
    """
    if isinstance(n_per_dimension, int):
        n_aod = n_ssa = n_g = n_height = n_per_dimension
    else:
        n_aod = n_per_dimension.get('aod', 10)
        n_ssa = n_per_dimension.get('ssa', 10)
        n_g = n_per_dimension.get('g', 10)
        n_height = n_per_dimension.get('height', 10)

    total_samples = n_aod * n_ssa * n_g * n_height

    print(f"\nGenerating grid with {n_aod}×{n_ssa}×{n_g}×{n_height} = {total_samples} samples...")

    # Create 1D grids for each parameter
    aod_550_grid = np.linspace(param_space.aod_range[0], param_space.aod_range[1], n_aod)
    ssa_grid = np.linspace(param_space.ssa_range[0], param_space.ssa_range[1], n_ssa)
    g_grid = np.linspace(param_space.g_range[0], param_space.g_range[1], n_g)
    height_grid = np.linspace(param_space.height_range[0], param_space.height_range[1], n_height)

    # Create meshgrid
    aod_mesh, ssa_mesh, g_mesh, height_mesh = np.meshgrid(
        aod_550_grid, ssa_grid, g_grid, height_grid, indexing='ij'
    )

    # Flatten
    aod_550_samples = aod_mesh.flatten()
    ssa_samples = ssa_mesh.flatten()
    g_samples = g_mesh.flatten()
    height_samples = height_mesh.flatten()

    # Create full wavelength spectra
    n_wl = len(param_space.wavelengths)
    aod_data = np.zeros((total_samples, n_wl))
    ssa_data = np.zeros((total_samples, n_wl))
    g_data = np.zeros((total_samples, n_wl))

    for i in range(total_samples):
        aod_spec, ssa_spec, g_spec = param_space.create_aerosol_spectrum(
            aod_550_samples[i],
            ssa_samples[i],
            g_samples[i],
            spectral_variation=0.1
        )
        aod_data[i] = aod_spec
        ssa_data[i] = ssa_spec
        g_data[i] = g_spec

    print("Grid Sampling complete")

    return {
        'aod': aod_data,
        'ssa': ssa_data,
        'g': g_data,
        'height': height_samples,
        'wavelengths': param_space.wavelengths
    }


# =============================================================================
# VISUALIZATION
# =============================================================================
def visualize_parameter_sampling(samples, save_path='parameter_sampling.png'):
    """
    Visualize the parameter space sampling in 2D projections.

    Parameters:
    -----------
    samples : dict
        Dictionary with aod, ssa, g, height arrays
    save_path : str
        Path to save the figure
    """
    # Extract mean values for spectral parameters
    aod_550 = np.array([np.interp(550, samples['wavelengths'], samples['aod'][i]) 
                        for i in range(len(samples['height']))])
    ssa_mean = np.mean(samples['ssa'], axis=1)
    g_mean = np.mean(samples['g'], axis=1)
    height = samples['height']

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # AOD vs SSA
    axes[0, 0].scatter(aod_550, ssa_mean, alpha=0.5, s=20)
    axes[0, 0].set_xlabel('AOD at 550nm', fontsize=11)
    axes[0, 0].set_ylabel('SSA (mean)', fontsize=11)
    axes[0, 0].set_title('AOD vs SSA', fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)

    # AOD vs G
    axes[0, 1].scatter(aod_550, g_mean, alpha=0.5, s=20)
    axes[0, 1].set_xlabel('AOD at 550nm', fontsize=11)
    axes[0, 1].set_ylabel('G (mean)', fontsize=11)
    axes[0, 1].set_title('AOD vs Asymmetry Parameter', fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)

    # AOD vs Height
    axes[0, 2].scatter(aod_550, height, alpha=0.5, s=20)
    axes[0, 2].set_xlabel('AOD at 550nm', fontsize=11)
    axes[0, 2].set_ylabel('Height (m)', fontsize=11)
    axes[0, 2].set_title('AOD vs Height', fontweight='bold')
    axes[0, 2].grid(True, alpha=0.3)

    # SSA vs G
    axes[1, 0].scatter(ssa_mean, g_mean, alpha=0.5, s=20)
    axes[1, 0].set_xlabel('SSA (mean)', fontsize=11)
    axes[1, 0].set_ylabel('G (mean)', fontsize=11)
    axes[1, 0].set_title('SSA vs Asymmetry Parameter', fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)

    # SSA vs Height
    axes[1, 1].scatter(ssa_mean, height, alpha=0.5, s=20)
    axes[1, 1].set_xlabel('SSA (mean)', fontsize=11)
    axes[1, 1].set_ylabel('Height (m)', fontsize=11)
    axes[1, 1].set_title('SSA vs Height', fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)

    # G vs Height
    axes[1, 2].scatter(g_mean, height, alpha=0.5, s=20)
    axes[1, 2].set_xlabel('G (mean)', fontsize=11)
    axes[1, 2].set_ylabel('Height (m)', fontsize=11)
    axes[1, 2].set_title('Asymmetry Parameter vs Height', fontweight='bold')
    axes[1, 2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Parameter sampling visualization saved to: {save_path}")
    plt.close()


def plot_spectral_aod(samples, n_examples=5, save_path='example_spectra.png'):
    """
    Plot example spectral profiles from the sampling.

    Parameters:
    -----------
    samples : dict
    n_examples : int
    save_path : str
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    wavelengths = samples['wavelengths']
    indices = np.linspace(0, len(samples['height'])-1, n_examples, dtype=int)

    for idx in indices:
        axes[0].plot(wavelengths, samples['aod'][idx], alpha=0.7, marker='o', markersize=3)
        axes[1].plot(wavelengths, samples['ssa'][idx], alpha=0.7, marker='o', markersize=3)
        axes[2].plot(wavelengths, samples['g'][idx], alpha=0.7, marker='o', markersize=3)

    axes[0].set_xlabel('Wavelength (nm)', fontsize=11)
    axes[0].set_ylabel('AOD', fontsize=11)
    axes[0].set_title('Aerosol Optical Depth', fontweight='bold')
    axes[0].set_xscale('log')
    axes[0].set_yscale('log')
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel('Wavelength (nm)', fontsize=11)
    axes[1].set_ylabel('SSA', fontsize=11)
    axes[1].set_title('Single Scattering Albedo', fontweight='bold')
    axes[1].set_xscale('log')
    axes[1].grid(True, alpha=0.3)

    axes[2].set_xlabel('Wavelength (nm)', fontsize=11)
    axes[2].set_ylabel('G', fontsize=11)
    axes[2].set_title('Asymmetry Parameter', fontweight='bold')
    axes[2].set_xscale('log')
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Example spectral AOD saved to: {save_path}")
    plt.close()


# =============================================================================
# FAST-J EXECUTION
# =============================================================================
def run_fastj_for_training_data(samples, executable_path='./fastJX',
                                checkpoint_file='fastj_training_checkpoint.json',
                                output_dir='fastj_training_results',
                                run_name='training_data',
                                store_mean_intensity=False,
                                output_flatten_method='surface_only',
                                incremental_save=True,
                                save_every=50,
                                save_format='numpy',
                                max_runs=None):
    """
    Run Fast-J for all generated parameter combinations.

    Parameters:
    -----------
    samples : dict
        Dictionary with aod, ssa, g, height, wavelengths
    executable_path : str
        Path to Fast-J executable
    checkpoint_file : str
        Checkpoint file for tracking progress
    output_dir : str
        Directory to save results
    run_name : str
        Name for this training dataset
    store_mean_intensity : bool
        Whether to store mean intensity data
    output_flatten_method : str
        How to process output ('surface_only', 'altitude_integrated', 'full_2d')
    incremental_save : bool
        Save results periodically
    save_every : int
        Save every N runs
    save_format : str
        'numpy', 'zarr', or 'hdf5'
    max_runs : int, optional
        Maximum number of runs (for testing)

    Returns:
    --------
    results_array : dask.array
        Array of j-values
    metadata : dict
        Metadata about runs
    """
    print("\n" + "="*60)
    print("RUNNING FAST-J FOR TRAINING DATA")
    print("="*60)

    # Load checkpoint
    completed_hashes = load_checkpoint_file(checkpoint_file)
    print(f"Found {len(completed_hashes)} completed runs in checkpoint")

    # Extract data
    aod_data = samples['aod']
    ssa_data = samples['ssa']
    g_data = samples['g']
    height_data = samples['height']
    wavelengths = samples['wavelengths']

    n_total = len(height_data)
    if max_runs:
        n_total = min(n_total, max_runs)

    print(f"Total samples to process: {n_total}")

    # Storage for results
    results_list = []
    run_hashes = []
    output_metadata = None
    runs_since_last_save = 0
    skipped_count = 0

    # Process each sample
    for i in range(n_total):
        current_aod = aod_data[i]
        current_ssa = ssa_data[i]
        current_g = g_data[i]
        current_height = height_data[i]

        # Generate hash
        run_hash = enhanced_generate_run_hash(
            current_aod, current_ssa, current_g,
            current_height, wavelengths, i
        )

        # Check if already completed
        if run_hash in completed_hashes:
            print(f"Run {i+1}/{n_total} (hash: {run_hash}) already completed - skipping")
            skipped_count += 1
            continue

        print(f"Processing run {i+1}/{n_total} (hash: {run_hash})")

        # Create input files and run
        try:
            write_JX_scatFile(wavelengths, current_aod, current_aod,
                              current_ssa, current_ssa, current_g, current_g)
            write_CTM_GrdCld(current_height)

            success = run_fastj_single(executable_path)

            if success:
                output_data = read_fastj_output(
                    store_mean_intensity=store_mean_intensity,
                    jvals_file='jVals.dat',
                    intensity_file='meanIntensity.dat'
                )

                if output_data is not None:
                    result_array, metadata = extract_output_arrays(
                        output_data, flatten_method=output_flatten_method
                    )

                    if len(result_array) > 0:
                        results_list.append(result_array)
                        run_hashes.append(run_hash)
                        runs_since_last_save += 1

                        if output_metadata is None:
                            output_metadata = metadata

                        save_checkpoint(run_hash, checkpoint_file)

                        print(f"  Run {run_hash} completed")

                        # Incremental save
                        if incremental_save and runs_since_last_save >= save_every:
                            print(f"\n--- Incremental Save ({len(results_list)} results) ---")

                            import dask.array as da
                            temp_results = da.from_array(
                                np.array(results_list),
                                chunks=(min(100, len(results_list)), -1)
                            )
                            temp_metadata = {
                                'run_hashes': run_hashes.copy(),
                                'total_runs': len(results_list),
                                'wavelengths': wavelengths,
                                'checkpoint_file': checkpoint_file,
                                'store_mean_intensity': store_mean_intensity,
                                'output_flatten_method': output_flatten_method,
                                'output_metadata': output_metadata,
                                'incremental_save': True
                            }

                            try:
                                saved_files = save_results(
                                    temp_results, temp_metadata,
                                    output_dir=output_dir,
                                    run_name=run_name,
                                    save_format=save_format,
                                    append_mode=True
                                )

                                if saved_files:
                                    print("  Incremental save successful")
                                    runs_since_last_save = 0
                                else:
                                    print("  Incremental save failed")
                            except Exception as e:
                                print(f"  Incremental save error: {e}")

                            print("--- Incremental Save Complete ---\n")
                    else:
                        print(f"  Run {run_hash} failed - no valid output")
                else:
                    print(f"  Run {run_hash} failed - could not parse output")
            else:
                print(f"  Run {run_hash} failed - Fast-J execution error")

        except Exception as e:
            print(f"  Run {run_hash} failed with exception: {e}")

    print(f"\nCompleted {len(results_list)} new runs")
    print(f"Skipped {skipped_count} already completed runs")

    # Convert to dask array
    import dask.array as da
    if results_list:
        results_np = np.array(results_list)
        print(f"Results shape: {results_np.shape}")

        if results_np.ndim == 2:
            chunks = (min(100, results_np.shape[0]), -1)
        elif results_np.ndim == 3:
            chunks = (min(100, results_np.shape[0]), -1, -1)
        else:
            chunks = tuple(min(100, dim) if i == 0 else -1
                           for i, dim in enumerate(results_np.shape))

        results_array = da.from_array(results_np, chunks=chunks)
    else:
        results_array = da.empty((0, 0))

    # Prepare metadata
    run_metadata = {
        'run_hashes': run_hashes,
        'total_runs': len(results_list),
        'wavelengths': wavelengths,
        'checkpoint_file': checkpoint_file,
        'store_mean_intensity': store_mean_intensity,
        'output_flatten_method': output_flatten_method,
        'output_metadata': output_metadata,
        'sampling_method': 'systematic',
        'parameter_ranges': {
            'aod': (samples['aod'].min(), samples['aod'].max()),
            'ssa': (samples['ssa'].min(), samples['ssa'].max()),
            'g': (samples['g'].min(), samples['g'].max()),
            'height': (samples['height'].min(), samples['height'].max())
        }
    }

    return results_array, run_metadata


def load_config(config_path):
    """
    Load configuration yaml file.
    """
    with open(config_path) as f:
        return yaml.safe_load(f)


def get_config():
    """
    Get configuration from CLI args or config file.
    """
    parser = argparse.ArgumentParser(
        description='Generate training data for Fast-J neural network'
    )

    parser.add_argument('--config', type=str, default='./configs/data_generation_default.yml',
                        help='Name of run configuration file')

    args = parser.parse_args()

    # If config files provided, load it and override with CLI args
    if args.config:
        config = load_config(args.config)
        return config


# =============================================================================
# MAIN PROGRAM
# =============================================================================
def main():
    print("="*60)
    print("Generate Training Data for Fast-J Neural Network")
    print("="*60)

    # =========================================================================
    # CONFIGURATION SECTION
    # =========================================================================
    # load config file to get everything
    config = get_config()
    # Sampling
    SAMPLING_METHOD = config['sampling']['method']
    N_SAMPLES = config['sampling']['n_samples']
    RANDOM_SEED = config['sampling']['random_seed']

    # Parameters
    AOD_RANGE = tuple(config['parameters']['aod_range'])
    SSA_RANGE = tuple(config['parameters']['ssa_range'])
    G_RANGE = tuple(config['parameters']['g_range'])
    HEIGHT_RANGE = tuple(config['parameters']['height_range'])

    # Fast-J execution settings
    EXECUTABLE_PATH = config['fastj']['executable_path']

    # Output
    OUTPUT_DIR = config['output']['dir']
    RUN_NAME = config['output']['run_name']
    CHECKPOINT_FILE = config['output'].get('checkpoint_file',
                                           f"{OUTPUT_DIR}/checkpoint.json")

    # Ensure path exists
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    OUTPUT_FLATTEN_METHOD = config['output']['flatten_method']
    SAVE_FORMAT = config['output']['save_format']
    INCREMENTAL_SAVE = config['output']['incremental_save']
    SAVE_EVERY = config['output']['save_every']

    # Settings that likely won't need to change
    # For grid sampling, specify per dimension:
    STORE_MEAN_INTENSITY = False
    GRID_SAMPLES_PER_DIM = {'aod': 8, 'ssa': 8, 'g': 8, 'height': 8}  # = 4096 total

    # Testing mode
    MAX_RUNS = None  # Set to small number (e.g., 10) for testing, None for all

    # Visualization
    VISUALIZE_SAMPLING = config['visualization']['enabled']

    if SAMPLING_METHOD in ['lhs', 'random']:
        print(f"  Number of samples: {N_SAMPLES}")
    else:
        total_grid = np.prod(list(GRID_SAMPLES_PER_DIM.values()))
        print(f"  Grid dimensions: {GRID_SAMPLES_PER_DIM}")
        print(f"  Total grid points: {total_grid}")
    print("  Parameter ranges:")
    print(f"    AOD: {AOD_RANGE}")
    print(f"    SSA: {SSA_RANGE}")
    print(f"    G: {G_RANGE}")
    print(f"    Height: {HEIGHT_RANGE}")

    # =========================================================================
    # STEP 1: DEFINE PARAMETER SPACE
    # =========================================================================
    param_space = AerosolParameterSpace(
        aod_range=AOD_RANGE,
        ssa_range=SSA_RANGE,
        g_range=G_RANGE,
        height_range=HEIGHT_RANGE
    )

    # =========================================================================
    # STEP 2: GENERATE SAMPLES
    # =========================================================================
    if SAMPLING_METHOD == 'lhs':
        samples = latin_hypercube_sampling(param_space, N_SAMPLES, RANDOM_SEED)
    elif SAMPLING_METHOD == 'random':
        samples = uniform_random_sampling(param_space, N_SAMPLES, RANDOM_SEED)
    elif SAMPLING_METHOD == 'grid':
        samples = grid_sampling(param_space, GRID_SAMPLES_PER_DIM, RANDOM_SEED)
    else:
        raise ValueError(f"Unknown sampling method: {SAMPLING_METHOD}")

    # =========================================================================
    # STEP 3: VISUALIZE SAMPLING (OPTIONAL)
    # =========================================================================
    if VISUALIZE_SAMPLING:
        fig1_savePath = OUTPUT_DIR + '/' + RUN_NAME + '_parameter_sampling.png'
        fig2_savePath = OUTPUT_DIR + '/' + RUN_NAME + '_spectralAOD.png'
        visualize_parameter_sampling(samples, save_path=fig1_savePath)
        plot_spectral_aod(samples, n_examples=5, save_path=fig2_savePath)

    # =========================================================================
    # STEP 4: RUN FAST-J FOR ALL SAMPLES
    # =========================================================================
    results_array, metadata = run_fastj_for_training_data(
        samples=samples,
        executable_path=EXECUTABLE_PATH,
        checkpoint_file=CHECKPOINT_FILE,
        output_dir=OUTPUT_DIR,
        run_name=RUN_NAME,
        store_mean_intensity=STORE_MEAN_INTENSITY,
        output_flatten_method=OUTPUT_FLATTEN_METHOD,
        incremental_save=INCREMENTAL_SAVE,
        save_every=SAVE_EVERY,
        save_format=SAVE_FORMAT,
        max_runs=MAX_RUNS
    )

    # =========================================================================
    # STEP 5: FINAL SAVE
    # =========================================================================
    if results_array.shape[0] > 0:
        print("\nSaving final results...")
        saved_files = save_results(
            results_array,
            metadata,
            output_dir=OUTPUT_DIR,
            run_name=RUN_NAME,
            save_format=SAVE_FORMAT,
            append_mode=True
        )

        if saved_files:
            print("\n" + "="*60)
            print("TRAINING DATA GENERATION COMPLETE!")
            print("="*60)
            print(f"Results saved to: {saved_files['results_file']}")
            print(f"Metadata saved to: {saved_files['metadata_file']}")
            print(f"Total samples: {metadata['total_runs']}")
            print("\nTo train the neural network:")
            print("  python fastj_nn_emulator.py")
            print(f"  # Set RUN_NAME = '{RUN_NAME}'")
        else:
            print("\nError saving results")
    else:
        print("\nNo results to save")


if __name__ == '__main__':
    main()
