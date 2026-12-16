# -*- coding: utf-8 -*-
"""
gears: Symbolic Regression for Viscoelastic Dissipation Potential Discovery.

This package implements a genetic programming (GP) framework for discovering
dissipation potentials phi*(A) in viscoelastic materials, specifically for
single-branch Generalized Maxwell Models.

Key features:
- Convexity-preserving grammar ensuring thermodynamic consistency
- Hybrid optimization: GP structure search + L-BFGS-B constant tuning
- Rollout-based fitness evaluation via explicit Euler integration
- Support for various ground-truth potentials (quadratic, Eyring-cosh, etc.)
- DMA-like sinusoidal strain protocols for benchmark generation

Main modules:
- gears.data.generators: Synthetic data generation with various potentials
- gears.models.symbolic.gp_potential: Core GP search and constant tuning
- gears.train.sr_baseline: Full training pipeline orchestration
- gears.preprocess.reconstruct: Internal variable reconstruction from data
- gears.simulate.rollout: Candidate rollout simulation
- gears.eval.metrics: Fitness metrics (nRMSE)
- gears.utils.plotting: Dataset and result visualization
- gears.cli.*: Command-line interfaces and benchmark scripts
"""

__all__ = []


