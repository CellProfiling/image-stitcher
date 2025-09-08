#!/usr/bin/env python3
"""
Script to run image registration on the brightfield dataset.
"""

import sys
from pathlib import Path

# Add the current directory to the Python path so we can import the module
sys.path.insert(0, str(Path(__file__).parent))

from image_stitcher.registration.tile_registration import process_multiple_timepoints

def main():
    # Dataset path
    dataset_path = "/home/noor01/data/mp21-07-21-2025/round2_brightfield"
    
    print("="*80)
    print("IMAGE REGISTRATION PROCESSING")
    print("="*80)
    print(f"Dataset: {dataset_path}")
    print()
    
    # Registration parameters
    overlap_diff_threshold = 10.0  # Allowed difference from initial guess (percentage)
    pou = 3.0                      # Percent overlap uncertainty
    ncc_threshold = 0.5           # Normalized cross correlation threshold
    edge_width = 320              # Width of edge strips for registration (pixels)
    tensor_engine = None          # Let it auto-detect (cupy -> torch -> numpy)
    
    print("Registration Parameters:")
    print(f"  overlap_diff_threshold: {overlap_diff_threshold}%")
    print(f"  pou (percent overlap uncertainty): {pou}%") 
    print(f"  ncc_threshold: {ncc_threshold}")
    print(f"  edge_width: {edge_width} pixels")
    print(f"  tensor_engine: {tensor_engine} (auto-detect)")
    print()
    
    try:
        # Run registration
        results = process_multiple_timepoints(
            base_directory=dataset_path,
            overlap_diff_threshold=overlap_diff_threshold,
            pou=pou,
            ncc_threshold=ncc_threshold,
            edge_width=edge_width,
            tensor_engine=tensor_engine
        )
        
        print("="*80)
        print("REGISTRATION COMPLETED SUCCESSFULLY!")
        print("="*80)
        print(f"Processed {len(results)} timepoints:")
        for timepoint, coords_df in results.items():
            print(f"  Timepoint {timepoint}: {len(coords_df)} coordinate entries")
        
        print()
        print("Updated coordinates.csv files have been saved in each timepoint directory.")
        print("Original coordinates have been backed up to 'original_coordinates/' directory.")
        
    except Exception as e:
        print("="*80)
        print("REGISTRATION FAILED!")
        print("="*80)
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())