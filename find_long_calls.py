import pandas as pd
import re


def parse_duration_to_seconds(duration_str: str) -> int:
    """Parse duration string like '0 min 52 sec' to total seconds."""
    if pd.isna(duration_str):
        return 0

    minutes = 0
    seconds = 0

    min_match = re.search(r'(\d+)\s*min', str(duration_str))
    sec_match = re.search(r'(\d+)\s*sec', str(duration_str))

    if min_match:
        minutes = int(min_match.group(1))
    if sec_match:
        seconds = int(sec_match.group(1))

    return minutes * 60 + seconds


def find_calls_longer_than_3_minutes(file_path: str = "data/calls_last10days_clean.xlsx") -> pd.DataFrame:
    """
    Find all calls with duration more than 3 minutes (180 seconds).

    Args:
        file_path: Path to the Excel file containing call data

    Returns:
        DataFrame containing only calls with duration > 3 minutes
    """
    df = pd.read_excel(file_path)

    # Parse duration to seconds
    df['duration_seconds'] = df['audio_duration'].apply(parse_duration_to_seconds)

    # Filter calls > 3 minutes (180 seconds)
    long_calls = df[df['duration_seconds'] > 180].copy()

    # Sort by duration descending
    long_calls = long_calls.sort_values('duration_seconds', ascending=False)

    return long_calls


if __name__ == "__main__":
    long_calls = find_calls_longer_than_3_minutes()

    print(f"Found {len(long_calls)} calls longer than 3 minutes\n")

    if len(long_calls) > 0:
        print("Summary:")
        print("-" * 60)
        for _, row in long_calls.iterrows():
            print(f"Duration: {row['audio_duration']}")
            print(f"Room: {row['room']}")
            print(f"Status: {row['call_status']} | Disposition: {row['call_disposition']}")
            print(f"Bot Score: {row['bot_score']}")
            print("-" * 60)
