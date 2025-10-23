# fastj_nn/__init__.py
"""
Fast-J Neural Network Emulator

A machine learning framework for emulating Fast-J photolysis rate calculations.

Quick Start
-----------

For prediction (most users):
    >>> from fastj_nn import FastJPredictor
    >>> predictor = FastJPredictor.from_checkpoint('fastj_model_best.pth')
    >>> j_values = predictor.predict_single(aod, ssa, g, height)

For training new models:
    >>> python -m fastj_nn.generate_training_data --config configs/default.yaml
    >>> python -m fastj_nn.train_nn --config configs/training_default.yaml
"""

__version__ = "1.0.0"
__author__ = "Adam Bell"
__email__ = "adamdrakebell@gmail.com"

# Import main user-facing classes
try:
    from .test_nn import FastJPredictor
    __all__ = ['FastJPredictor']
except ImportError as e:
    # If test_nn module fails to import, still allow package import
    import warnings
    warnings.warn(f"Could not import FastJPredictor: {e}")
    __all__ = []


# Provide access to training utilities without importing heavy dependencies
def get_data_generator():
    """
    Lazy import for data generation module.

    Returns:
        module: generate_training_data module

    Example:
        >>> from fastj_nn import get_data_generator
        >>> gen = get_data_generator()
        >>> gen.main()
    """
    from . import generate_training_data
    return generate_training_data


def get_trainer():
    """
    Lazy import for training module.

    Returns:
        module: train_nn module

    Example:
        >>> from fastj_nn import get_trainer
        >>> trainer = get_trainer()
        >>> trainer.main()
    """
    from . import train_emulator
    return train_emulator


# Package metadata
def get_version():
    """Return package version"""
    return __version__


def get_info():
    """Print package info"""
    info = f"""
    Fast-J Neural Network Emulator v{__version__}
    ============================================

    A machine learning framework for emulating Fast-J photolysis rates.

    Key Features:
    - Rapid j-value predictions (>100x faster than Fast-J)
    - Multiple sampling methods (LHS, random, grid)
    - Flexible neural network architectures (MLP, ResNet)
    - Log-scaled loss for wide dynamic ranges
    - YAML-based configuration

    Documentation: https://github.com/bellad1/fastj-nn-emulator
    """
    print(info)
    return info


__all__ = ['FastJPredictor', 'get_training_tools']
