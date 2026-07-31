"""
Download Pyrfume olfactory datasets for cross-dataset evaluation.

Usage:
    pip install pyrfume
    python scripts/download_pyrfume.py

Output:
    data/pyrfume/behavior.csv
    data/pyrfume/molecules.csv
"""

import os
from pathlib import Path


def main():
    try:
        import pyrfume
    except ImportError:
        print("Installing pyrfume ...")
        os.system("pip install pyrfume -q")
        import pyrfume

    out_dir = Path("data/pyrfume")
    out_dir.mkdir(parents=True, exist_ok=True)

    datasets = [
        ("leffingwell/behavior.csv", "behavior.csv"),
        ("leffingwell/molecules.csv", "molecules.csv"),
    ]

    fallback_datasets = [
        ("goodscents/behavior.csv", "behavior.csv"),
        ("goodscents/molecules.csv", "molecules.csv"),
    ]

    success = True
    for remote_path, local_name in datasets:
        print(f"Downloading {remote_path} ...")
        try:
            df = pyrfume.load_data(remote_path)
            save_path = out_dir / local_name
            df.to_csv(save_path)
            print(f"  Saved: {save_path}  ({df.shape[0]} rows, {df.shape[1]} cols)")
        except Exception as e:
            print(f"  Failed: {e}")
            success = False

    if not success:
        print("\nLeffingwell download failed, trying GoodScents fallback...")
        for remote_path, local_name in fallback_datasets:
            print(f"Downloading {remote_path} ...")
            try:
                df = pyrfume.load_data(remote_path)
                save_path = out_dir / local_name
                df.to_csv(save_path)
                print(f"  Saved: {save_path}  ({df.shape[0]} rows, {df.shape[1]} cols)")
            except Exception as e:
                print(f"  Failed: {e}")

    saved_files = list(out_dir.glob("*.csv"))
    if saved_files:
        print(f"\nDone! {len(saved_files)} files saved to {out_dir}/")
        for f in saved_files:
            size_kb = f.stat().st_size / 1024
            print(f"  {f.name}  ({size_kb:.1f} KB)")
    else:
        print("\nNo files downloaded. Check network connection.")


if __name__ == "__main__":
    main()
