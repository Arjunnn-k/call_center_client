#!/usr/bin/env python3
"""
Analyze call durations from the filtered CSV data
"""

import pandas as pd
import numpy as np

def format_duration(ms):
    """Convert milliseconds to readable format (MM:SS)"""
    if pd.isna(ms):
        return "N/A"
    seconds = int(ms / 1000)
    minutes = seconds // 60
    secs = seconds % 60
    return f"{minutes}:{secs:02d}"

def analyze_durations():
    """Analyze and display call duration statistics"""

    print("Reading filtered calls data...")
    df = pd.read_csv('data/filtered_calls.csv')

    # Convert duration from milliseconds to seconds
    df['duration_seconds'] = df['duration'] / 1000
    df['duration_minutes'] = df['duration_seconds'] / 60
    df['duration_formatted'] = df['duration'].apply(format_duration)

    print(f"\n=== Duration Analysis for {len(df)} Calls ===\n")

    # Basic statistics
    print("Duration Statistics (in seconds):")
    print(f"  Mean:     {df['duration_seconds'].mean():.1f}s ({df['duration_minutes'].mean():.2f} min)")
    print(f"  Median:   {df['duration_seconds'].median():.1f}s ({df['duration_minutes'].median():.2f} min)")
    print(f"  Min:      {df['duration_seconds'].min():.1f}s ({df['duration_minutes'].min():.2f} min)")
    print(f"  Max:      {df['duration_seconds'].max():.1f}s ({df['duration_minutes'].max():.2f} min)")
    print(f"  Std Dev:  {df['duration_seconds'].std():.1f}s")

    print("\n" + "="*60)

    # Duration ranges
    print("\nDuration Distribution:")
    bins = [0, 30, 60, 120, 180, 300, 600, float('inf')]
    labels = ['0-30s', '30s-1min', '1-2min', '2-3min', '3-5min', '5-10min', '10min+']
    df['duration_range'] = pd.cut(df['duration_seconds'], bins=bins, labels=labels)

    range_counts = df['duration_range'].value_counts().sort_index()
    for range_name, count in range_counts.items():
        pct = (count / len(df)) * 100
        print(f"  {range_name:12s}: {count:3d} calls ({pct:5.1f}%)")

    print("\n" + "="*60)

    # By call type
    print("\nDuration by Call Type:")
    type_stats = df.groupby('type')['duration_seconds'].agg(['count', 'mean', 'median', 'min', 'max'])
    type_stats['mean_min'] = type_stats['mean'] / 60
    type_stats['median_min'] = type_stats['median'] / 60

    for call_type in type_stats.index:
        stats = type_stats.loc[call_type]
        print(f"\n  {call_type.upper()}:")
        print(f"    Count:      {int(stats['count'])} calls")
        print(f"    Mean:       {stats['mean']:.1f}s ({stats['mean_min']:.2f} min)")
        print(f"    Median:     {stats['median']:.1f}s ({stats['median_min']:.2f} min)")
        print(f"    Range:      {stats['min']:.1f}s - {stats['max']:.1f}s")

    print("\n" + "="*60)

    # Shortest and longest calls
    print("\nTop 5 Shortest Calls:")
    shortest = df.nsmallest(5, 'duration_seconds')[['room', 'type', 'duration_formatted', 'duration_seconds']]
    for idx, row in shortest.iterrows():
        print(f"  {row['room']:50s} | {row['type']:6s} | {row['duration_formatted']:>6s} ({row['duration_seconds']:.0f}s)")

    print("\nTop 5 Longest Calls:")
    longest = df.nlargest(5, 'duration_seconds')[['room', 'type', 'duration_formatted', 'duration_seconds']]
    for idx, row in longest.iterrows():
        print(f"  {row['room']:50s} | {row['type']:6s} | {row['duration_formatted']:>6s} ({row['duration_seconds']:.0f}s)")

    # Save enhanced CSV
    output_file = 'data/filtered_calls_with_duration_analysis.csv'
    df.to_csv(output_file, index=False)
    print(f"\n\nEnhanced data saved to: {output_file}")

    return df

if __name__ == "__main__":
    df = analyze_durations()
