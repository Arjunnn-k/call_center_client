#!/usr/bin/env python3
"""
Verify audio durations by downloading from S3 and checking with ffprobe
"""

import pandas as pd
import subprocess
import tempfile
import os
import requests
from tqdm import tqdm

def get_audio_duration_ffprobe(file_path):
    """Get audio duration using ffprobe"""
    try:
        result = subprocess.run(
            [
                'ffprobe',
                '-v', 'error',
                '-show_entries', 'format=duration',
                '-of', 'default=noprint_wrappers=1:nokey=1',
                file_path
            ],
            capture_output=True,
            text=True,
            timeout=10
        )
        if result.returncode == 0:
            return float(result.stdout.strip())
        return None
    except Exception as e:
        print(f"Error getting duration: {e}")
        return None

def download_and_verify_duration(s3_url):
    """Download audio file from S3 and get its actual duration"""
    try:
        # Create temporary file
        with tempfile.NamedTemporaryFile(suffix='.ogg', delete=False) as tmp_file:
            tmp_path = tmp_file.name

        # Download file
        response = requests.get(s3_url, timeout=30)
        response.raise_for_status()

        with open(tmp_path, 'wb') as f:
            f.write(response.content)

        # Get duration
        duration = get_audio_duration_ffprobe(tmp_path)

        # Clean up
        os.unlink(tmp_path)

        return duration

    except Exception as e:
        print(f"Error processing {s3_url}: {e}")
        return None

def verify_durations(num_samples=10, verify_all=False):
    """Verify audio durations from S3"""

    print("Reading filtered calls data...")
    df = pd.read_csv('data/filtered_calls.csv')

    print(f"\nTotal calls with S3 URLs: {len(df)}")

    # Check if ffprobe is available
    try:
        subprocess.run(['ffprobe', '-version'], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("\nERROR: ffprobe not found. Please install ffmpeg:")
        print("  brew install ffmpeg  (on macOS)")
        print("  sudo apt install ffmpeg  (on Ubuntu)")
        return

    if verify_all:
        calls_to_verify = df
        print(f"\nVerifying ALL {len(df)} calls...")
    else:
        # Sample random calls
        calls_to_verify = df.sample(min(num_samples, len(df)))
        print(f"\nVerifying {len(calls_to_verify)} random sample calls...")

    # Add columns for verification
    df['actual_duration_seconds'] = None
    df['duration_seconds_csv'] = df['duration'] / 1000
    df['duration_diff'] = None

    verified_count = 0
    error_count = 0

    for idx in tqdm(calls_to_verify.index, desc="Verifying durations"):
        row = df.loc[idx]
        s3_url = row['s3Url']

        # Download and get actual duration
        actual_duration = download_and_verify_duration(s3_url)

        if actual_duration is not None:
            df.loc[idx, 'actual_duration_seconds'] = actual_duration
            csv_duration = row['duration'] / 1000  # Convert ms to seconds
            diff = abs(actual_duration - csv_duration)
            df.loc[idx, 'duration_diff'] = diff
            verified_count += 1
        else:
            error_count += 1

    print(f"\n\n=== Verification Results ===")
    print(f"Successfully verified: {verified_count}")
    print(f"Errors: {error_count}")

    if verified_count > 0:
        verified = df[df['actual_duration_seconds'].notna()].copy()

        print(f"\nDuration Comparison (CSV vs Actual):")
        print(f"  Mean CSV duration:    {verified['duration_seconds_csv'].mean():.1f}s")
        print(f"  Mean Actual duration: {verified['actual_duration_seconds'].mean():.1f}s")
        print(f"  Mean difference:      {verified['duration_diff'].mean():.1f}s")
        print(f"  Max difference:       {verified['duration_diff'].max():.1f}s")

        print(f"\nSample Comparisons:")
        print("-" * 100)
        print(f"{'Room':<50} {'CSV (s)':>10} {'Actual (s)':>10} {'Diff (s)':>10}")
        print("-" * 100)

        for idx, row in verified.head(10).iterrows():
            print(f"{row['room']:<50} {row['duration_seconds_csv']:>10.1f} {row['actual_duration_seconds']:>10.1f} {row['duration_diff']:>10.1f}")

        # Save results
        output_file = 'data/verified_durations.csv'
        df.to_csv(output_file, index=False)
        print(f"\n\nVerification results saved to: {output_file}")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Verify audio durations from S3')
    parser.add_argument('--samples', type=int, default=10, help='Number of samples to verify (default: 10)')
    parser.add_argument('--all', action='store_true', help='Verify all calls (takes a long time)')

    args = parser.parse_args()

    verify_durations(num_samples=args.samples, verify_all=args.all)
