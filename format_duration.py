#!/usr/bin/env python3
"""
Format duration column to readable format: "X min Y sec"
"""

import pandas as pd

def format_duration(ms):
    """Convert milliseconds to 'X min Y sec' format"""
    if pd.isna(ms):
        return "N/A"

    total_seconds = int(ms / 1000)
    minutes = total_seconds // 60
    seconds = total_seconds % 60

    return f"{minutes} min {seconds} sec"

def create_clean_csv():
    """Create clean CSV with single formatted duration column"""

    print("Reading filtered calls data...")
    df = pd.read_csv('data/filtered_calls.csv')

    # Replace the duration column (which is in milliseconds) with formatted version
    print("Formatting durations...")
    df['duration'] = df['duration'].apply(format_duration)

    # Save to new file
    output_file = 'data/calls_with_formatted_duration.csv'
    df.to_csv(output_file, index=False)

    print(f"\n✓ Saved to: {output_file}")
    print(f"Total calls: {len(df)}")

    # Show some examples
    print("\nSample durations:")
    print("-" * 80)
    for idx, row in df.head(10).iterrows():
        print(f"  {row['room']:<50} {row['duration']}")

    return df

if __name__ == "__main__":
    df = create_clean_csv()
