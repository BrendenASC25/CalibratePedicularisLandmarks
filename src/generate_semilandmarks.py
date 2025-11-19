import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.spatial import KDTree

# Import phyloshape and our landmark generation functions
from phyloshape.shape import Shape
from find_planes import (
    get_beak_points,
    get_galea_points, 
    get_lobe_points,
    get_tube_points  # Our new function!
)


def load_data(csv_path, mesh_path):
   
    print(f"Loading manual landmarks from: {csv_path}")
    manual_df = pd.read_csv(csv_path)
    
    print(f"Loading 3D mesh from: {mesh_path}")
    shape = Shape(mesh_path)
    
    print("Building KDTree for spatial queries...")
    kdtree = KDTree(shape.vertices.coords)
    
    return manual_df, shape, kdtree


def generate_all_semilandmarks(manual_df, shape, kdtree, num_points=30):
    """Generate all semi-landmarks for the Pedicularis flower."""
    all_semilandmarks = {}
    
    # Generate beak semi-landmarks
    print(f"\n[1/4] Generating beak semi-landmarks ({num_points} points per edge)...")
    try:
        beak_points = get_beak_points(
            manual_landmarks_df=manual_df,
            shape=shape,
            shape_kdtree=kdtree,
            num_points=num_points
        )
        # Flatten all beak edges into single array
        all_semilandmarks['beak'] = np.vstack(beak_points)
        print(f"  ✓ Generated {len(all_semilandmarks['beak'])} beak points")
    except Exception as e:
        print(f"  ✗ Error generating beak: {e}")
        all_semilandmarks['beak'] = np.array([])
    
    # Generate galea semi-landmarks
    print(f"\n[2/4] Generating galea semi-landmarks...")
    try:
        galea_points = get_galea_points(
            manual_landmarks_df=manual_df,
            shape=shape,
            shape_kdtree=kdtree,
            num_ray_points=num_points,
            num_fan_points=15
        )
        all_semilandmarks['galea'] = np.array(galea_points)
        print(f"  ✓ Generated {len(all_semilandmarks['galea'])} galea points")
    except Exception as e:
        print(f"  ✗ Error generating galea: {e}")
        all_semilandmarks['galea'] = np.array([])
    
    # Generate lobe semi-landmarks
    print(f"\n[3/4] Generating lobe semi-landmarks...")
    try:
        lobe_points, lobe_angles = get_lobe_points(
            manual_landmarks_df=manual_df,
            shape=shape,
            shape_kdtree=kdtree,
            num_ray_points=20,
            num_fan_points=num_points
        )
        all_semilandmarks['lobes'] = np.array(lobe_points)
        print(f"  ✓ Generated {len(all_semilandmarks['lobes'])} lobe points")
    except Exception as e:
        print(f"  ✗ Error generating lobes: {e}")
        all_semilandmarks['lobes'] = np.array([])
    
    # Generate tube semi-landmarks (YOUR NEW CODE!)
    print(f"\n[4/4] Generating tube semi-landmarks ({num_points} points per edge)...")
    try:
        tube_points = get_tube_points(
            manual_landmarks_df=manual_df,
            shape=shape,
            shape_kdtree=kdtree,
            num_points=num_points
        )
        # Flatten all tube edges into single array
        all_semilandmarks['tube'] = np.vstack(tube_points)
        print(f"  ✓ Generated {len(all_semilandmarks['tube'])} tube points")
    except Exception as e:
        print(f"  ✗ Error generating tube: {e}")
        all_semilandmarks['tube'] = np.array([])
    
    return all_semilandmarks


def save_semilandmarks(semilandmarks, output_path):
    # Save semi-landmarks to CSV
     {output_path}")
    
    # Combine all points into single dataframe
    rows = []
    for structure, points in semilandmarks.items():
        for i, (x, y, z) in enumerate(points):
            rows.append({
                'Structure': structure,
                'Point_ID': i,
                'X': x,
                'Y': y,
                'Z': z
            })
    
    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    print(f"  ✓ Saved {len(df)} total semi-landmarks")
    print(f"\nBreakdown by structure:")
    for structure, points in semilandmarks.items():
        print(f"  - {structure}: {len(points)} points")


def main():
    """Main entry point for the script."""
    # Set up command line argument parsing
    parser = argparse.ArgumentParser(
        description='Generate semi-landmarks from manual Pedicularis landmarks',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python generate_semilandmarks.py --input manual_lm.csv --mesh flower.ply --output semi_lm.csv
  
  # Generate more points (higher resolution)
  python generate_semilandmarks.py --input manual_lm.csv --mesh flower.ply --output semi_lm.csv --num-points 50
        """
    )
    
    parser.add_argument('--input', '-i', required=True,
                        help='Input CSV file with manual landmarks')
    parser.add_argument('--mesh', '-m', required=True,
                        help='Input 3D mesh file (.ply format)')
    parser.add_argument('--output', '-o', required=True,
                        help='Output CSV file for semi-landmarks')
    parser.add_argument('--num-points', '-n', type=int, default=30,
                        help='Number of points per structure (default: 30)')
    
    args = parser.parse_args()
    
    # Validate inputs exist
    if not Path(args.input).exists():
        print(f"ERROR: Input file not found: {args.input}")
        return 1
    if not Path(args.mesh).exists():
        print(f"ERROR: Mesh file not found: {args.mesh}")
        return 1
    
    print("=" * 70)
    print("PEDICULARIS SEMI-LANDMARK GENERATOR")
    print("=" * 70)
    
    # Load data
    manual_df, shape, kdtree = load_data(args.input, args.mesh)
    
    # Generate semi-landmarks
    semilandmarks = generate_all_semilandmarks(
        manual_df, shape, kdtree, 
        num_points=args.num_points
    )
    
    # Save results
    save_semilandmarks(semilandmarks, args.output)
    
    print("\n" + "=" * 70)
    print("DONE! ✓")
    print("=" * 70)
    
    return 0


if __name__ == '__main__':
    exit(main())