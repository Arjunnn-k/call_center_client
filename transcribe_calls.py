#!/usr/bin/env python3
"""
Transcribe call audio files using ElevenLabs API
"""

import os
import pandas as pd
import requests
import tempfile
from elevenlabs import ElevenLabs
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import time

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class CallTranscriber:
    """Transcribe call audio files using ElevenLabs API"""

    def __init__(self, max_workers=20, api_key=None):
        """
        Initialize the transcriber.

        Args:
            max_workers: Number of threads for parallel processing (default: 20)
            api_key: ElevenLabs API key (if None, uses environment variable)
        """
        self.max_workers = max_workers
        self.api_key = api_key or os.getenv(
            'ELEVENLABS_API_KEY',
            'sk_cbe6399d99abad88d8abab1321a38a25e9e63aab22d1c351'
        )

    def _transcribe_single_audio(self, idx, url):
        """Transcribe a single audio file using ElevenLabs API with speaker diarization."""
        max_retries = 3

        for attempt in range(max_retries):
            try:
                # Download audio file
                logger.info(f"[{idx+1}] Downloading audio from S3...")
                response = requests.get(url, timeout=120)
                if response.status_code != 200:
                    logger.error(f"[{idx+1}] Failed to download: HTTP {response.status_code}")
                    return (idx, None)

                with tempfile.NamedTemporaryFile(suffix='.ogg', delete=False) as tmp:
                    tmp.write(response.content)
                    tmp_path = tmp.name

                try:
                    # Initialize ElevenLabs client
                    client = ElevenLabs(api_key=self.api_key)

                    # Read audio file
                    with open(tmp_path, 'rb') as audio_file:
                        audio_data = audio_file.read()

                    logger.info(f"[{idx+1}] Transcribing with ElevenLabs...")
                    # Transcribe using ElevenLabs with speaker diarization
                    transcript_response = client.speech_to_text.convert(
                        file=audio_data,
                        language_code='hi',  # Hindi
                        num_speakers=2,  # Agent and Customer
                        diarize=True,  # Enable speaker diarization
                        model_id='scribe_v1'
                    )

                    # Format transcript with timestamps and speaker labels
                    formatted_segments = []

                    # ElevenLabs returns 'words' with speaker_id
                    if hasattr(transcript_response, 'words') and transcript_response.words:
                        current_speaker = None
                        current_text = []
                        current_start = 0

                        for word in transcript_response.words:
                            speaker_id = word.speaker_id if hasattr(word, 'speaker_id') else 'Unknown'
                            # Map speaker IDs to friendly names
                            speaker = 'Agent' if speaker_id == 'speaker_0' else 'Customer' if speaker_id == 'speaker_1' else speaker_id

                            if speaker != current_speaker and current_text:
                                # Save previous segment
                                mins, secs = divmod(int(current_start), 60)
                                timestamp = f"{mins}:{secs:02d}"
                                formatted_segments.append(f"[{timestamp}] {current_speaker}: {' '.join(current_text)}")
                                current_text = []

                            if speaker != current_speaker:
                                current_speaker = speaker
                                current_start = word.start if hasattr(word, 'start') else 0

                            word_text = word.text.strip() if hasattr(word, 'text') else ''
                            if word_text:
                                current_text.append(word_text)

                        # Don't forget last segment
                        if current_text:
                            mins, secs = divmod(int(current_start), 60)
                            timestamp = f"{mins}:{secs:02d}"
                            formatted_segments.append(f"[{timestamp}] {current_speaker}: {' '.join(current_text)}")

                    # Fallback to full text if no words
                    elif hasattr(transcript_response, 'text') and transcript_response.text:
                        formatted_segments.append(f"[0:00] {transcript_response.text}")

                    result = "\n".join(formatted_segments)
                    logger.info(f"[{idx+1}] ✓ Transcription complete ({len(formatted_segments)} segments)")
                    return (idx, result if result else None)

                finally:
                    os.unlink(tmp_path)

            except Exception as e:
                logger.error(f"[{idx+1}] Attempt {attempt+1}/{max_retries} failed: {str(e)}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)  # Exponential backoff
                    continue
                return (idx, f"Error: {str(e)}")

    def transcribe_csv(self, csv_path, url_column='s3Url', output_path=None, limit=None):
        """
        Transcribe all calls in a CSV file.

        Args:
            csv_path: Path to CSV file with S3 URLs
            url_column: Name of column containing S3 URLs (default: 's3Url')
            output_path: Path to save output CSV (default: adds '_transcribed' to input name)
            limit: Maximum number of calls to transcribe (default: None = all)

        Returns:
            DataFrame with transcriptions
        """
        logger.info(f"Reading CSV: {csv_path}")
        df = pd.read_csv(csv_path)

        if url_column not in df.columns:
            logger.error(f"Column '{url_column}' not found in CSV")
            return None

        logger.info(f"Total calls in CSV: {len(df)}")

        # Apply limit if specified
        if limit:
            df = df.head(limit)
            logger.info(f"Limited to first {limit} calls")

        # Initialize transcript column
        df['transcript'] = None

        # Get URLs to transcribe
        urls = df[url_column].tolist()
        total = len(urls)

        logger.info(f"Starting transcription of {total} calls with {self.max_workers} threads...")
        logger.info("="*80)

        # Parallel processing
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(self._transcribe_single_audio, idx, url): idx
                for idx, url in enumerate(urls)
            }

            completed = 0
            for future in as_completed(futures):
                idx, transcript = future.result()
                if transcript:
                    df.at[idx, 'transcript'] = transcript
                completed += 1

                if completed % 10 == 0 or completed == total:
                    logger.info(f"Progress: {completed}/{total} completed ({(completed/total*100):.1f}%)")

        # Count successful transcriptions
        successful = df['transcript'].notna().sum()
        logger.info("="*80)
        logger.info(f"✅ Transcription complete: {successful}/{total} successful")

        # Save output
        if output_path is None:
            base_name = os.path.splitext(csv_path)[0]
            output_path = f"{base_name}_transcribed.xlsx"

        # Save as Excel
        df.to_excel(output_path, index=False, engine='openpyxl')
        logger.info(f"💾 Saved to Excel: {output_path}")

        # Also save CSV backup
        csv_backup = output_path.replace('.xlsx', '.csv')
        df.to_csv(csv_backup, index=False)
        logger.info(f"💾 CSV backup saved: {csv_backup}")

        return df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Transcribe call audio files using ElevenLabs')
    parser.add_argument('--input', '-i', type=str,
                       default='data/calls_with_formatted_duration.csv',
                       help='Input CSV file path')
    parser.add_argument('--output', '-o', type=str, default=None,
                       help='Output Excel file path (default: input_transcribed.xlsx)')
    parser.add_argument('--url-column', type=str, default='s3Url',
                       help='Name of column containing S3 URLs (default: s3Url)')
    parser.add_argument('--limit', '-l', type=int, default=None,
                       help='Maximum number of calls to transcribe (default: all)')
    parser.add_argument('--workers', '-w', type=int, default=20,
                       help='Number of parallel workers (default: 20)')
    parser.add_argument('--api-key', type=str, default=None,
                       help='ElevenLabs API key (default: from env)')

    args = parser.parse_args()

    # Create transcriber
    transcriber = CallTranscriber(max_workers=args.workers, api_key=args.api_key)

    # Run transcription
    df = transcriber.transcribe_csv(
        csv_path=args.input,
        url_column=args.url_column,
        output_path=args.output,
        limit=args.limit
    )

    if df is not None:
        print("\n" + "="*80)
        print("TRANSCRIPTION SUMMARY")
        print("="*80)
        print(f"Total calls: {len(df)}")
        print(f"Transcribed: {df['transcript'].notna().sum()}")
        print(f"Failed: {df['transcript'].isna().sum()}")
        print("="*80)
