"""Traffic Scene Understanding Demo - Updated to use refactored pipeline.

This file has been refactored into smaller modules in the inference/pipeline/ directory.
This demo now serves as a simple example of how to use the new modular pipeline.
"""

from inference.pipeline import run_scene_understanding_pipeline

if __name__ == "__main__":

    # --- Input: Image or Video ---
    sample_input = "datasets/cityscapes/leftImg8bit/test/bielefeld/bielefeld_000000_011367_leftImg8bit.png"

    # Use the refactored pipeline
    run_scene_understanding_pipeline(sample_input)
