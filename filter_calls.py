#!/usr/bin/env python3
"""
Filter out calls without s3Url from the CSV data
"""

import pandas as pd
import os

# File paths
input_file = 'data/last300_calls.csv'
output_file = 'data/filtered_calls.csv'

def filter_calls_with_s3url():
    """Remove all calls that don't have an s3Url"""

    print(f"Reading data from {input_file}...")
    df = pd.read_csv(input_file)

    print(f"Total calls: {len(df)}")

    # Count empty s3Url entries
    empty_s3url = df['s3Url'].isna() | (df['s3Url'] == '')
    empty_count = empty_s3url.sum()
    print(f"Calls without s3Url: {empty_count}")

    # Filter to keep only calls with s3Url
    filtered_df = df[~empty_s3url].copy()

    print(f"Calls with s3Url: {len(filtered_df)}")

    # Save filtered data
    filtered_df.to_csv(output_file, index=False)
    print(f"\nFiltered data saved to {output_file}")

    # Print summary statistics
    print("\n=== Summary ===")
    print(f"Original calls: {len(df)}")
    print(f"Removed (no s3Url): {empty_count}")
    print(f"Remaining calls: {len(filtered_df)}")
    print(f"Retention rate: {len(filtered_df)/len(df)*100:.1f}%")

    return filtered_df

if __name__ == "__main__":
    filtered_df = filter_calls_with_s3url()
